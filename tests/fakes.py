"""Small CPU stand-ins for the frozen Qwen3-VL encoder and reader, and the shared builders of
AcquisitionLoops, predictor states, candidate cells and training runs."""

from __future__ import annotations

import json
import random
import signal
from copy import copy
from dataclasses import asdict, fields, is_dataclass, replace
from typing import cast

import av
import numpy as np
import torch

from ocula import utils
from ocula.data.acquisition import Clip
from ocula.models.geometry import SensorConfig, render, sensor_layout
from ocula.models.predictor import GazePredictor, GazePredictorConfig
from ocula.models.qwen3 import FoveatedEncoder, Observation
from ocula.rollout import AcquisitionLoop
from ocula.training import predictor as tr
from ocula.training.predictor import PredictorConfig
from scripts.evaluate import Loop

FEATURE_DIM = 8


def write_video(path, frames: int, size: int = 32):
    """An mpeg4 video of flat frames, frame i of value 3i (mod 255)."""
    container = av.open(str(path), "w")
    stream = container.add_stream("mpeg4", rate=30)
    stream.width = stream.height = size
    stream.pix_fmt = "yuv420p"
    for i in range(frames):
        frame = av.VideoFrame.from_ndarray(
            np.full((size, size, 3), i * 3 % 255, dtype=np.uint8), format="rgb24"
        )
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def frames(
    count: int = 4, height: int = 128, width: int = 224, seed: int = 0
) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.randint(0, 256, (3, height, width), generator=generator, dtype=torch.uint8)
        for _ in range(count)
    ]


def pairs(count: int, height: int, width: int, seed: int = 0) -> list[torch.Tensor]:
    """`count` native pairs (2, 3, H, W): consecutive frames of frames(2 * count, ...)."""
    single = frames(2 * count, height, width, seed)
    return [torch.stack(single[i : i + 2]) for i in range(0, 2 * count, 2)]


def same(left, right):
    """Assert two values equal exactly, through dataclasses, mappings and sequences."""
    assert type(left) is type(right)
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif is_dataclass(left):
        for f in fields(left):
            same(getattr(left, f.name), getattr(right, f.name))
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            same(a, b)
    else:
        assert left == right


class FakeEncoder:
    """The real sensor layout and renderer; features are a fixed projection of each
    token's mean colour, which is also its reader embedding."""

    def __init__(self, *, pixels: int = 8192, radius: float = 0.1) -> None:
        self.sensor = SensorConfig(pixels=pixels, radius=radius)
        generator = torch.Generator().manual_seed(7)
        self.projection = torch.randn(3, FEATURE_DIM, generator=generator)

    def identity(self) -> dict:
        return dict(encoder="fake", sensor=asdict(self.sensor))

    def layout(self, size, fixation, fovea: bool):
        gaze = fixation.tolist() if torch.is_tensor(fixation) else list(fixation)
        return sensor_layout(size, gaze, fovea, self.sensor)

    def encode(self, frame, fixation, fovea: bool) -> Observation:
        """A native pair (2, 3, H, W) is read as its two frames' mean colours."""
        layout = self.layout(tuple(frame.shape[-2:]), fixation, fovea)
        views = frame if frame.ndim == 4 else frame[None]
        colours = torch.stack(
            [render(view, layout).mean((2, 3)).reshape(-1, 4, 3).mean(1) for view in views]
        ).mean(0)
        features = colours @ self.projection
        count = len(features)
        return Observation(
            features=features,
            deep=features[:, None].expand(count, 4, FEATURE_DIM).clone(),
            xy=torch.from_numpy(layout.token_centres()).float(),
            extent=torch.from_numpy(layout.token_extents()).float(),
            fixation=torch.as_tensor(fixation).detach().float().cpu().clone(),
            layout=layout,
            embeds=colours,
            deepstack=(),
        )


def gaze_predictor(*, seed: int = 3, routing: int = 7) -> GazePredictor:
    torch.manual_seed(seed)
    config = GazePredictorConfig(
        feature_dim=FEATURE_DIM,
        dim=16,
        heads=2,
        memory_slots=2,
        memory_blocks=1,
        action_blocks=1,
        routing=routing,
    )
    return GazePredictor(config).eval()


def predictor(**kwargs) -> AcquisitionLoop:
    encoder = cast(FoveatedEncoder, FakeEncoder())
    return AcquisitionLoop(gaze_predictor(**kwargs), encoder, nominal_dt=0.3)


NUMBERS = (0, 9, 18, 27, 36, 45)
STAMPS = (0.0, 0.3, 0.6, 0.9, 1.2, 1.5)
POINTS = {"27": dict(x=0.3, y=0.3), "36": dict(x=0.7, y=0.6), "45": dict(x=0.5, y=0.2)}
PROMPT = "Which colour is the ball? A red B blue C green D yellow. Answer with the letter."


def cohort():
    """One manifest video with two two-option questions, of categories easy and hard."""
    return [
        dict(
            bench="b",
            video_id="v",
            media="v.mp4",
            records=[
                dict(
                    question_uid=f"q{i}",
                    question="What?",
                    options=["A. x", "B. y"],
                    answer="A",
                    meta=dict(category=category),
                )
                for i, category in enumerate(["easy", "hard"])
            ],
        )
    ]


def release(root):
    """A one-video release under `root`: (manifest, labels path), the manifest a dict with its fit
    split and the labels the video's POINTS."""
    clock = [dict(frame_index=n, pts=t) for n, t in zip(NUMBERS, STAMPS, strict=True)]
    entry = dict(
        video=["perception_test", "v"],
        parent="p",
        source="perception_test",
        entry_sha256="e",
        plan=dict(selected=clock, reader_indices=list(range(len(clock)))),
    )
    labels = root / "labels.jsonl"
    labels.write_text(json.dumps(dict(video=entry["video"], parent="p", frames=POINTS)) + "\n")
    manifest = dict(manifest_sha256="m", fit=[entry], splits=dict(fit=[entry]))
    return manifest, labels


def evaluator_reads(loop: AcquisitionLoop) -> dict:
    """scripts.evaluate's read of `loop` (episodes of 16 observations) and a uniform read
    through a copy of its encoder, as read -> (encoder, settings, placements, kind)."""
    return dict(
        gaze=(loop.encoder, None, Loop(loop, 16, loop.prior), "gaze"),
        uniform=(copy(loop.encoder), None, None, "uniform"),
    )


def warp_predictor(alpha=0.43):
    base = predictor()
    base.encoder.sensor = replace(base.encoder.sensor, alpha=alpha)
    return AcquisitionLoop(
        base.predictor,
        base.encoder,
        nominal_dt=0.6,
        initial_read="centre_warp",
        decode_mode="ranked_ior",
    )


def cells():
    p = GazePredictor(GazePredictorConfig(feature_dim=8, dim=16, heads=2))
    x = torch.tensor([0.05, 0.35, 0.65, 0.9])
    lower = torch.stack([x, torch.full_like(x, 0.4)], -1)
    width = torch.full_like(lower, 0.1)
    out = dict(
        routing=torch.tensor([4.0, 1.0, 0.0, -1.0], requires_grad=True),
        base=torch.zeros(4, 2),
        delta=torch.zeros(4, 2, requires_grad=True),
        raw_sigma=torch.zeros(4, 2, requires_grad=True),
        lower=lower,
        width=width,
    )
    return p, out, p.position_distribution(out)


def run(tmp_path, monkeypatch, *, steps=1, stop_after=0, **overrides):
    """Train a fresh fake Predictor on a one-video release; returns (out, episode rows)."""
    manifest, labels = release(tmp_path)
    monkeypatch.setattr(utils, "init_distributed", lambda *_, **__: (0, 1, torch.device("cpu")))
    monkeypatch.setattr(tr, "load_acquisition_manifest", lambda _: manifest)
    monkeypatch.setattr(
        tr, "clock_contract", lambda _, expected: dict(expected=expected, nominal_dt=0.3)
    )

    def window(entry, first, count, threads=1):
        index = slice(first, first + count)
        return Clip(frames(len(NUMBERS))[index], list(STAMPS[index]), list(NUMBERS[index]), [])

    monkeypatch.setattr(tr, "load_acquisition_window", window)
    monkeypatch.setattr(tr, "build_predictor", lambda *args, **kwargs: predictor())
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *args: torch.get_rng_state())
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args: 0)
    config = PredictorConfig(
        manifest="m",
        weights="w",
        labels=str(labels),
        steps=steps,
        batch_videos=1,
        **overrides,
    )
    out = tmp_path / "run"
    tr.train_predictor(config, out, stop_after=stop_after)
    log = next(out.glob("train_rank0_*.jsonl"))
    return out, [json.loads(line)["episodes"][0] for line in log.read_text().splitlines()]


def cpu_run(monkeypatch) -> None:
    """A single-threaded CPU rank with the global RNGs seeded."""
    monkeypatch.setattr(utils, "init_distributed", lambda *_, **__: (0, 1, torch.device("cpu")))
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 0)
    torch.set_num_threads(1)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
