#!/usr/bin/env python3
r"""Score Qwen3-VL on a benchmark manifest (scripts/data/build_manifest.py). Each read is
`pair:FRAMES:PIXELS[:sSIDE][|READ][#COMP]`. The Ocula reader reads native pairs: consecutive sampled
frames [f0, f1] form one observation, read at one gaze on the sensor's grid at PIXELS and available at
f1's time (an odd last frame pairs with itself).

    FRAMES  N: N frames spread evenly over the decodable frames (np.linspace, first and last kept);
            DTs@CAP: a fixed clock, the last frame at/before each DT tick, spread to CAP if more.
    sSIDE   optional: the input resolution, every decoded frame first shrunk (bicubic, antialiased)
            so its short side is at most SIDE, as if the source were recorded at that size.
    READ    `uniform` (default; every observation read whole), a `--label-set` NAME as
            `NAME:ALPHA[:RADIUS]` (a warp of strength ALPHA at each stored placement), or a
            `--predictor` NAME as `NAME:ALPHA[:RADIUS]`: every observation encoded once at the
            fixation the Predictor chose from the observations before it, and the Reader answers
            from those observations. RADIUS defaults to 0.1. Gaze reads run in episodes of
            --episode-frames observations, each starting with the --initial-read (a whole read, or
            a warp at the centre).
    #COMP   optional, uniform reads: `xF[.METHOD ARG]` encodes a grid F times denser per side
            than the read's own, then compresses its reader tokens (ocula/models/compress.py: pool
            or medoid per ARG x ARG group; rand, evs or divprune keeping ARG percent).

Warp and uniform reads at one PIXELS share the token grid, so their tokens are equal per question.
Options keep their official order. A row holds the letter-restricted argmax (`correct`), the correct
letter's log-probability over the letters (`logp`) and the visual tokens.

    python -m scripts.evaluate --weights WEIGHTS --initial-read centre_warp \
        --manifest M.jsonl --out OUT --predictor centre=centre \
        --reads pair:0.3s@256:16384 "pair:0.3s@256:16384|centre:0.43"

A learned predictor must match the loaded Reader tower, including its adapter identity.
Its checkpoint is validated at the trained sensor before an explicitly requested alpha transfer.
Its contract's initial read must be the --initial-read.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
import weakref
from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from ocula.data.acquisition import Clip
from ocula.data.eval_protocol import (
    decoded_frames,
    fixed_denominator_summary,
    legal_frames,
    local_media,
    pair_clip,
    parse_frames,
    sample_frames,
    sampling_receipt,
    seeded_random_gaze,
    shrink_short_side,
    validate_manifest,
    validate_scores,
    video_parent,
)
from ocula.data.labels import GazeLabel, load_labels
from ocula.data.mcq import LETTERS, score_option_logits
from ocula.data.source_clock import decode_grouped
from ocula.models.compress import COMPRESS_VERSION, Compression, compress, encoded_layout
from ocula.models.geometry import SensorConfig, planned_raster, raster_plan, sensor_layout
from ocula.models.qwen3 import (
    NATIVE_PAIR,
    EmbeddedReader,
    FoveatedEncoder,
    load_qwen3,
    weights_identity,
)
from ocula.models.tower import FoveatedTower
from ocula.training.qa import score_questions
from ocula.utils import (
    atomic_write,
    file_hash,
    gather,
    init_distributed,
    prepare_run_dir,
)


class ReportingReader(EmbeddedReader):
    """Preserve unrounded MCQ outputs without changing the shared reader's math."""

    def answer(self, observations, stamps, queries):
        outputs = super().answer(observations, stamps, queries)
        self.option_outputs = [output.detach().float().cpu() for output in outputs]
        return outputs


def attach_option_outputs(rows, records, reader):
    if not isinstance(reader, ReportingReader):
        return
    for row, record, logits in zip(rows, records, reader.option_outputs, strict=True):
        letters = list(LETTERS[: len(record["options"])])
        prediction, exact = score_option_logits(logits, letters)
        row["prediction"] = prediction
        row["option_labels"] = letters
        row["option_logp_exact"] = exact


def parse_read(read: str) -> tuple[str, int, str, int | None]:
    """(frames, pixels, reader read, input short side) of `pair:FRAMES:PIXELS[:sSIDE][|READ]`,
    optionally ending in a uniform read's `#COMPRESSION` (read_compression)."""
    read, _, compression = read.partition("#")
    if compression:
        Compression.parse(compression)
        if read.partition("|")[2] not in ("", "uniform"):
            raise ValueError(f"only a uniform read is compressed, got {read!r}")
    head, _, spec = read.partition("|")
    mode, frames, pixels, *rest = head.split(":")
    parse_frames(frames)
    side = None
    if rest:
        if len(rest) != 1 or not rest[0].startswith("s") or int(rest[0][1:]) < 32:
            raise ValueError(f"the input resolution is sSIDE, got {read!r}")
        side = int(rest[0][1:])
    if mode != "pair" or int(pixels) < 1024:
        raise ValueError(f"a read is pair:FRAMES:PIXELS[:sSIDE][|READ], got {read!r}")
    return frames, int(pixels), spec or "uniform", side


def read_compression(read: str) -> Compression | None:
    """A read's `#xF[.METHOD ARG]` (ocula/models/compress.py): the read's grid encoded F times
    denser per side, then its reader tokens pooled or selected."""
    text = read.partition("#")[2]
    return Compression.parse(text) if text else None


def read_name(read: str) -> str:
    """A read's file stem."""
    for a, b in ((":", "_"), ("|", "__"), ("@", "_at_"), ("#", "__")):
        read = read.replace(a, b)
    return read


@dataclass(frozen=True)
class ReadSettings:
    """A read's sensor and episode protocol."""

    sensor: SensorConfig
    initial_read: str
    episode_frames: int


def parse_kind(spec: str, pixels: int, kinds) -> tuple[SensorConfig, str]:
    """(sensor, kind) of a read's READ: `uniform`, or `KIND:ALPHA[:RADIUS]` for a kind in
    `kinds`."""
    if spec == "uniform":
        return SensorConfig(pixels=pixels, alpha=0.0), "uniform"
    kind, *values = spec.split(":")
    if kind not in kinds or not 1 <= len(values) <= 2 or not all(values):
        raise ValueError(f"a read is uniform or one of {kinds} with :ALPHA[:RADIUS], got {spec!r}")
    radius = dict(radius=float(values[1])) if len(values) > 1 else {}
    return SensorConfig(pixels=pixels, alpha=float(values[0]), **radius), kind


def uniform_placements(sensor: SensorConfig):
    """Every observation read whole."""

    def place(clip: Clip, entry: dict) -> tuple[list, list]:
        layouts = [
            sensor_layout((int(f.shape[-2]), int(f.shape[-1])), (0.5, 0.5), False, sensor)
            for f in clip.frames
        ]
        return layouts, [torch.tensor([0.5, 0.5]) for _ in layouts]

    return place


def replay_placements(
    labels: dict[tuple[str, ...], dict[int, GazeLabel]],
    sensor: SensorConfig,
    *,
    initial_read: str,
    episode_frames: int,
):
    """Render source-coordinate labels; centre-warp replay requires a complete reset ledger."""

    def place(clip: Clip, entry: dict) -> tuple[list, list]:
        points = labels.get(tuple(entry["video"]), {})
        layouts, fixations = [], []
        for index, frame in enumerate(clip.frames):
            reset = index % episode_frames == 0
            label = (
                points.get(int(clip.numbers[index]))
                if index or initial_read == "centre_warp"
                else None
            )
            if initial_read == "centre_warp":
                if label is None or not label.has_gaze or label.fovea is False:
                    raise ValueError(
                        "centre-warp replay requires a foveated label for every observation"
                    )
                if reset and (label.x, label.y) != (0.5, 0.5):
                    raise ValueError("centre-warp replay reset must be at the centre")
            fovea = initial_read == "centre_warp" or (label is not None and label.has_gaze)
            point = (
                [0.5, 0.5]
                if (initial_read == "centre_warp" and reset)
                or label is None
                or label.x is None
                or label.y is None
                else [label.x, label.y]
            )
            layout = sensor_layout(
                (int(frame.shape[-2]), int(frame.shape[-1])), point, fovea, sensor
            )
            layouts.append(layout)
            fixations.append(torch.tensor(point, dtype=torch.float32))
        return layouts, fixations

    return place


def _scored_rows(reader, observations, clip: Clip, records, **extra) -> list[dict]:
    """Each record scored by the Reader on `observations`, with their visual tokens."""
    plan = [(index, 0) for index in range(len(records))]
    scores = score_questions(reader, observations, clip.stamps, records, plan)
    attach_option_outputs(scores, records, reader)
    return [
        dict(
            score,
            visual_tokens=sum(o.tokens for o in observations),
            fovea_frames=sum(bool(o.fovea) for o in observations),
            observation_visual_tokens=[o.tokens for o in observations],
            observation_grids=[list(o.layout.grid) for o in observations],
            **extra,
        )
        for score in scores
    ]


@torch.no_grad()
def dup_scores(
    reader, encoder, placements, clip: Clip, key: tuple, records, compression=None, encoded=None
) -> list[dict]:
    """Each record scored by the reader on the read's `placements`; a compressed read encodes its
    nested grid once per `encoded` key (shared by the video's reads)."""
    layouts, fixations = placements(clip, dict(video=list(key)))
    receipt = None
    if compression is None:
        observations = encoder.encode_frames(clip.frames, layouts, fixations, taps=False)
    else:
        cache, cache_key = encoded
        if cache_key not in cache:
            layouts = [
                encoded_layout(tuple(frame.shape[-2:]), encoder.sensor.pixels, compression.factor)
                for frame in clip.frames
            ]
            cache[cache_key] = encoder.encode_frames(clip.frames, layouts, fixations, taps=False)
        observations, receipt = compress(
            cache[cache_key], compression, key=key, numbers=clip.numbers
        )
    extra = {} if receipt is None else dict(compression=receipt)
    return _scored_rows(reader, observations, clip, records, **extra)


@dataclass
class Loop:
    """A shared-encoder policy or explicit, episode-matched position control."""

    policy: object | None
    chunk: int
    prior: tuple[float, float] = (0.5, 0.5)
    control: str = "centre"
    seed: int | None = None
    initial_read: str = "uniform"
    decode_mode: str = "greedy"
    sensor_transfer: dict | None = None


def control_target(target: str) -> tuple[str, int | None] | None:
    """Decode explicit controls; any other spec is a predictor checkpoint."""
    if target in ("centre", "warp-alpha0"):
        return target, None
    if target.startswith("seededrandom"):
        name, separator, seed = target.partition(":")
        if name != "seededrandom" or not separator or not seed:
            raise ValueError("a random control is seededrandom:INTEGER")
        try:
            return name, int(seed)
        except ValueError as error:
            raise ValueError("a random control is seededrandom:INTEGER") from error
    return None


def loop_control_gaze(loop: Loop, source_key: tuple, episode_frame: int, frame: int):
    """Pure uniform random positions, stable across process ranks, retries, and question order."""
    if loop.control != "seededrandom":
        return (0.5, 0.5)
    return seeded_random_gaze(loop.seed, source_key, episode_frame, frame)


def read_protocol_receipt(
    loop: Loop | None = None,
    sensor=None,
    *,
    kind: str | None = None,
    initial_read: str = "uniform",
    episode_frames: int | None = None,
) -> dict:
    """Make precision/renderer differences visible rather than merging unlike mechanisms."""
    receipt = dict(
        reader="EmbeddedReader",
        head="float32_hidden_and_weight_projection",
        temporal_packing=NATIVE_PAIR,
        comparison_track="shared_reader_mechanism",
    )
    if loop is None and kind == "uniform":
        return dict(receipt, control="uniform", renderer="uniform_lattice")
    if loop is None and initial_read == "centre_warp":
        return dict(
            receipt,
            control="replayed_placements",
            renderer="radial_sampled_layout",
            initial_read=initial_read,
            episode_frames=episode_frames,
            first_frame="centre warp at every episode boundary",
            replay_control=True,
            sensor_alpha=None if sensor is None else sensor.alpha,
        )
    if loop is None:
        return dict(
            receipt,
            control="legacy_placements",
            renderer="layout_dependent; legacy fovea may mix centre and random",
        )
    return dict(
        receipt,
        control="learned_policy" if loop.policy is not None else loop.control,
        renderer=(
            "radial_sampled_layout"
            if loop.initial_read == "centre_warp"
            else "uniform_lattice_first; radial_sampled_layout_after_first"
        ),
        first_frame=f"{loop.initial_read} at prior at every episode boundary",
        initial_read=loop.initial_read,
        decode_mode=loop.decode_mode if loop.policy is not None else None,
        sensor_transfer=loop.sensor_transfer,
        prior=list(loop.prior),
        episode_frames=loop.chunk,
        position_distribution=(
            "iid_uniform_unit_square"
            if loop.control == "seededrandom" and loop.policy is None
            else None
        ),
        random_seed=loop.seed if loop.policy is None else None,
        random_key="seed, benchmark/video, episode-first source frame, source frame",
        sensor_alpha=None if sensor is None else sensor.alpha,
        same_renderer_control=loop.policy is None,
        replay_control=False,
    )


def load_predictor(
    checkpoint: str,
    sensor,
    model,
    tower,
    base: str,
    device,
    *,
    allow_sensor_transfer: bool = False,
):
    """A trained predictor reading through this run's tower at the read's own sensor, rebuilt from
    its checkpoint's contract (loop_from_checkpoint), which this run's weights and adapter must
    match."""
    from ocula.training.predictor import loop_from_checkpoint

    policy, _ = loop_from_checkpoint(checkpoint, model, tower, weights_id=base, device=device)
    trained = policy.encoder.sensor
    if trained != sensor and not allow_sensor_transfer:
        raise ValueError(f"a shared read needs the predictor's sensor {trained}, got {sensor}")
    policy.sensor_transfer = None
    if trained != sensor:
        if replace(trained, alpha=sensor.alpha) != sensor:
            raise ValueError("sensor transfer only changes alpha; pixels and radius must match")
        if policy.initial_read == "centre_warp" and sensor.alpha <= 0:
            raise ValueError("centre_warp requires positive evaluation alpha")
        policy.encoder = copy(policy.encoder)
        policy.encoder.sensor = sensor
        policy.sensor_transfer = dict(
            version="explicit_alpha_transfer_v1",
            trained_sensor=asdict(trained),
            evaluated_sensor=asdict(sensor),
        )
    # Reference and optimized evaluation share the same frozen inference
    # contract; this changes autograd bookkeeping, not weights or outputs.
    return policy.eval().requires_grad_(False)


def control_layout(loop: Loop, clip: Clip, start: int, index: int, sensor, source_key):
    """The layout of observation `index` of the episode starting at `start` when no Predictor
    reads it: the prior first, then the loop's control positions."""
    gaze = (
        loop.prior
        if index == start
        else loop_control_gaze(loop, source_key, int(clip.numbers[start]), int(clip.numbers[index]))
    )
    fovea = index > start or loop.initial_read == "centre_warp"
    return sensor_layout(tuple(clip.frames[index].shape[-2:]), gaze, fovea, sensor)


@torch.no_grad()
def loop_scores(
    reader,
    encoder,
    loop: Loop,
    clip: Clip,
    records,
    sensor,
    source_key: tuple | None = None,
) -> list[dict]:
    """Each record scored on the shared encoder's own observations (see the module docstring)."""
    observations = []
    for start in range(0, len(clip.frames), loop.chunk):
        frames, stamps = (
            clip.frames[start : start + loop.chunk],
            clip.stamps[start : start + loop.chunk],
        )
        if loop.policy is not None and len(frames) > 1:
            observations += loop.policy.rollout(frames, stamps, mode=loop.decode_mode).observations
            continue
        layouts = [
            control_layout(loop, clip, start, index, sensor, source_key)
            for index in range(start, start + len(frames))
        ]
        fixations = [torch.tensor(lay.gaze, dtype=torch.float32) for lay in layouts]
        observations += encoder.encode_frames(frames, layouts, fixations, taps=False)
    return _scored_rows(reader, observations, clip, records)


def score_video(
    video: dict,
    reads: dict,
    reader,
    encoders,
    *,
    media_root: Path | str | None = None,
) -> dict[str, list[dict]]:
    """Every read's rows for one video; each sampled frame is decoded once. If a sampled packet
    is never output (edit-list tail), the frames are re-sampled among the decoder's real outputs."""
    media_ctx = (
        local_media(video["media"])
        if media_root is None
        else local_media(video["media"], media_root=media_root)
    )
    with media_ctx as media:
        pts, legal, cut = legal_frames(media, video)

        def run(indices):
            outputs = score_frames(video, reads, media, pts, indices, reader, encoders)
            if cut is not None:
                for rows in outputs.values():
                    for row in rows:
                        row.setdefault("sampling", {})["frame_cut"] = cut
            return outputs

        try:
            return run(legal)
        except RuntimeError as error:
            if "missing frame_index" not in str(error):
                raise
            return run(decoded_frames(media, pts, legal, cut))


def score_frames(video, reads, media, pts, legal, reader, encoders) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    meta = {r["question_uid"]: r["meta"] for r in video["records"]}
    key = (video["bench"], video["video_id"])
    decoded: dict[int, np.ndarray] = {}
    shrunk: dict[tuple, np.ndarray] = {}
    encoded: dict[tuple, list] = {}  # compressed reads' nested-grid observations, encoded once
    clips: dict[tuple, tuple] = {}  # (FRAMES, sSIDE) -> its indices, frames and native pairs
    for read, (frames_spec, pixels, _, side) in reads.items():
        start = time.monotonic()
        if (frames_spec, side) not in clips:
            indices = sample_frames(pts, legal, frames_spec)
            missing = [i for i in indices if i not in decoded]
            if missing:
                images = decode_grouped(media, [dict(frame_index=i, pts=pts[i]) for i in missing])
                decoded.update({i: np.asarray(images[i].convert("RGB")) for i in missing})
            for i in indices:
                if (side, i) not in shrunk:
                    shrunk[(side, i)] = shrink_short_side(decoded[i], side)
            frames = [shrunk[(side, i)] for i in indices]
            tensors = [torch.from_numpy(f.transpose(2, 0, 1).copy()) for f in frames]
            clip = pair_clip(tensors, pts, indices, video["records"])
            clips[frames_spec, side] = indices, frames, clip
        indices, frames, clip = clips[frames_spec, side]
        encoder, settings, placements, kind = encoders[read]
        if isinstance(placements, Loop):
            rows = loop_scores(
                reader, encoder, placements, clip, video["records"], settings.sensor, key
            )
        else:
            compression = read_compression(read)
            shared = (encoded, (frames_spec, pixels, side, getattr(compression, "factor", 1)))
            rows = dup_scores(
                reader,
                encoder,
                placements,
                clip,
                key,
                video["records"],
                **({} if compression is None else dict(compression=compression, encoded=shared)),
            )
        seconds = time.monotonic() - start
        validate_scores(rows, video["records"])
        sampling = sampling_receipt(pts, legal, indices, frames_spec)
        protocol = read_protocol_receipt(
            placements if isinstance(placements, Loop) else None,
            settings.sensor,
            kind=kind,
            initial_read=settings.initial_read,
            episode_frames=settings.episode_frames,
        )
        for row in rows:
            row.update(
                read_protocol=protocol,
                bench=video["bench"],
                video=video["video_id"],
                parent=video_parent(video),
                frames=len(indices),
                seconds=seconds,
                meta=meta[row["uid"]],
                source_size=list(frames[0].shape[:2]),
                sampling=sampling,
            )
        out[read] = rows
    return out


@contextlib.contextmanager
def memoize_geometry(planner: Callable[..., tuple] = raster_plan) -> Iterator[Callable[[], None]]:
    """While open, compute each radial warp of a (frame size, gaze, sensor) once, with its raster
    plan (`planner`: the execution's), instead of once per frame: the same computations, so the same
    tokens. Yields the function that forgets the warps (call it per video); geometry's functions are
    restored on exit."""
    from ocula.models import geometry

    radial, raster = geometry.radial_layout, geometry.general_raster
    layouts: dict = {}
    plans: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    def radial_layout(size_hw, gaze, config):
        key = (size_hw, gaze, config)
        if key not in layouts:
            layouts[key] = radial(size_hw, gaze, config)
        return layouts[key]

    def general_raster(frame, layout):
        plan = plans.get(layout)
        if plan is None or plan[0] != frame.device:
            plan = plans[layout] = planner(layout, frame.device)
        return planned_raster(frame, plan)

    geometry.radial_layout, geometry.general_raster = radial_layout, general_raster
    try:
        yield layouts.clear
    finally:
        geometry.radial_layout, geometry.general_raster = radial, raster


def build_dup_reads(
    reads: dict,
    model,
    tower,
    base: str,
    label_sets: dict,
    predictors: dict | None = None,
    *,
    initial_read: str,
    episode_frames: int = 16,
    allow_sensor_transfer: bool = False,
):
    """read -> (encoder, settings, placements, kind) for every read; a predictor read's placements
    are its Loop."""
    predictors = predictors or {}
    out = {}
    for read, (frames_spec, pixels, spec, _) in reads.items():
        sensor, kind = parse_kind(spec, pixels, (*label_sets, *predictors))
        settings = ReadSettings(sensor, initial_read, episode_frames)
        if kind in predictors:
            control = control_target(predictors[kind])
            if control is not None:
                name, seed = control
                if name == "warp-alpha0" and sensor.alpha != 0:
                    raise ValueError("warp-alpha0 requires an explicit :0 read strength")
                encoder = FoveatedEncoder(model, tower, sensor, weights_id=base)
                loop = Loop(
                    None, episode_frames, control=name, seed=seed, initial_read=initial_read
                )
                out[read] = (encoder, settings, loop, kind)
                continue
            policy = load_predictor(
                predictors[kind],
                sensor,
                model,
                tower,
                base,
                model.device,
                allow_sensor_transfer=allow_sensor_transfer,
            )
            if policy.initial_read != initial_read:
                raise ValueError(
                    f"{read}: the predictor was trained with {policy.initial_read} resets, "
                    f"not --initial-read {initial_read}"
                )
            clock = parse_frames(frames_spec)[1]
            step = None if clock is None else 2 * clock
            if step is None or not math.isclose(step, policy.nominal_dt):
                raise ValueError(
                    f"{read}: the reader's observation clock must be the predictor's {policy.nominal_dt} s"
                )
            out[read] = (
                policy.encoder,
                settings,
                Loop(
                    policy,
                    episode_frames,
                    policy.prior,
                    initial_read=policy.initial_read,
                    decode_mode=policy.decode_mode,
                    sensor_transfer=policy.sensor_transfer,
                ),
                kind,
            )
            continue
        encoder = FoveatedEncoder(model, tower, sensor, weights_id=base)
        placements = (
            uniform_placements(sensor)
            if kind == "uniform"
            else replay_placements(
                label_sets[kind],
                sensor,
                initial_read=initial_read,
                episode_frames=episode_frames,
            )
        )
        out[read] = (encoder, settings, placements, kind)
    return out


def has_learned_policy(encoders: dict) -> bool:
    """Whether at least one selected read executes a learned gaze predictor."""
    return any(
        isinstance(loop, Loop) and loop.policy is not None for _, _, loop, _ in encoders.values()
    )


def resolve_runtime(
    requested: str,
    device: torch.device | str,
    encoders: dict,
    *,
    compiled_flow: bool = False,
) -> str:
    """Resolve `requested` ({auto, fast, reference}) once per panel for `device` and `encoders`."""
    if requested not in ("auto", "fast", "reference"):
        raise ValueError(f"unknown inference runtime: {requested}")
    is_cuda = torch.device(device).type == "cuda"
    if requested == "fast":
        if compiled_flow:
            raise ValueError("--compiled-flow cannot be combined with --runtime fast")
        if not is_cuda:
            raise ValueError("--runtime fast requires CUDA; use --runtime reference on CPU")
        return "fast"
    if requested == "reference" or compiled_flow:
        return "reference"
    return "fast" if is_cuda and has_learned_policy(encoders) else "reference"


@dataclass
class Execution:
    """How a panel runs: the raster planner its foveated reads render with (memoize_geometry), each
    read's (encoder, settings, placements, kind) to score, and the report's record of it."""

    raster_plan: Callable[..., tuple]
    encoders: dict
    metadata: dict


@contextlib.contextmanager
def inference_execution(name: str, encoders: dict):
    """The panel's Execution under torch.no_grad(). Keep one context open for the panel.

    reference runs the reads' own objects with geometry's raster plan. fast
    (runtime/fast.py) applies the exact sensor path to every applicable read and runs each
    learned read through a new policy over the same frozen predictor and encoder; Qwen
    ViT/Reader execution keeps its reference path.
    """
    with torch.no_grad():
        if name == "reference":
            yield Execution(raster_plan, encoders, dict(name=name))
        elif name == "fast":
            from ocula.runtime.fast import fast_runtime

            policies = [
                loop.policy
                for _, _, loop, _ in encoders.values()
                if isinstance(loop, Loop) and loop.policy is not None
            ]
            with fast_runtime(policies) as runtime:
                metadata = dict(
                    name=name,
                    scope=(
                        "exact sensor for all applicable reads; learned predictor optimization; "
                        "common vision unchanged"
                    ),
                    applied_reads=list(encoders),
                    configuration=runtime.identity(),
                )
                run_encoders = dict(encoders)
                for read, (encoder, settings, loop, kind) in encoders.items():
                    if isinstance(loop, Loop) and loop.policy is not None:
                        loop = replace(loop, policy=runtime.policy(loop.policy))
                        run_encoders[read] = (encoder, settings, loop, kind)
                try:
                    yield Execution(runtime.sensor.raster_plan, run_encoders, metadata)
                finally:
                    metadata["rank_stats"] = runtime.stats
        else:
            raise ValueError(f"unknown inference runtime: {name}")


def parse_args() -> argparse.Namespace:
    """The checked command line; --label-set and --predictor come back as NAME -> value dicts."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--weights", required=True, help="the base Qwen3-VL weights")
    parser.add_argument(
        "--initial-read",
        choices=("uniform", "centre_warp"),
        required=True,
        help="the first read of every gaze episode: whole, or a warp at the centre",
    )
    parser.add_argument(
        "--episode-frames", type=int, default=16, help="observations per gaze episode"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--media-root",
        type=Path,
        default=None,
        help="base directory for relative media paths in the manifest "
        "(falls back to OCULA_MEDIA_ROOT or data/media)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reads", nargs="+", required=True)
    parser.add_argument(
        "--label-set",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="gaze labels by (bench, video_id) and source frame, read by reads of kind NAME",
    )
    parser.add_argument(
        "--vision-lora", type=Path, help="the Reader's vision LoRA (merged; every read)"
    )
    parser.add_argument(
        "--predictor",
        action="append",
        default=[],
        metavar="NAME=CHECKPOINT",
        help="a gaze predictor run inside the read (shared encoder), read by reads of kind NAME; "
        "NAME=centre, NAME=warp-alpha0 (read strength :0), or NAME=seededrandom:SEED gives "
        "an explicit control with the same first-frame/reset/rendering rules",
    )
    parser.add_argument("--limit", type=int, default=0, help="only the first N videos (smoke)")
    parser.add_argument(
        "--allow-sensor-transfer",
        action="store_true",
        help="validate the trained predictor, then explicitly transfer only its evaluation alpha",
    )
    parser.add_argument(
        "--runtime",
        choices=("auto", "fast", "reference"),
        default="auto",
        help="inference execution: auto selects fast on CUDA when at least one selected read uses "
        "a learned predictor (unless --compiled-flow is passed), otherwise reference; fast keeps "
        "the original Qwen ViT/Reader and optimizes only sensor execution and predictor/data "
        "transfers; weights, inputs, decisions and scoring remain unchanged",
    )
    parser.add_argument(
        "--compiled-flow",
        action="store_true",
        help="compile the reference runtime's sensor flow (runtime.flow.optimized_flow, checked "
        "against NumPy on its first call); pins --runtime auto to reference and excludes "
        "--runtime fast",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.compiled_flow and args.runtime == "fast":
        parser.error("--compiled-flow cannot be combined with --runtime fast")
    if len(set(args.reads)) != len(args.reads):
        parser.error("duplicate --reads are ambiguous")
    args.label_set = dict(item.split("=", 1) for item in args.label_set)
    if "uniform" in args.label_set:
        raise SystemExit("label set names must differ from uniform")
    args.predictor = dict(item.split("=", 1) for item in args.predictor)
    if set(args.predictor) & ({"uniform"} | set(args.label_set)):
        raise SystemExit("predictor names must differ from uniform and the label sets")
    if args.episode_frames < 2:
        raise SystemExit("--episode-frames must be at least 2")
    return args


@dataclass
class Scoring:
    """What a rank's scoring leaves for the reports: its rows per read, and every rank's
    failures and runtime records."""

    encoders: dict
    rows: dict[str, list[dict]]
    failures: list[dict]
    runtime: dict
    weights_identity: str
    vision_lora: dict | None


def score_manifest(args, reads: dict, label_sets: dict, videos, rank, world, device) -> Scoring:
    """Load the Reader, build every read and score this rank's share of the videos, each video's
    reads together; a video that fails is recorded with its questions and skipped."""
    model, processor = load_qwen3(args.weights, device)
    base = weights_identity(args.weights)
    vision_lora = None
    if args.vision_lora:
        from ocula.models.lora import load_vision_lora

        meta = load_vision_lora(model, args.vision_lora, expected_base_identity=base)
        vision_lora = dict(
            path=str(args.vision_lora.resolve()), sha256=file_hash(args.vision_lora), meta=meta
        )
    tower = FoveatedTower(model.model.visual).to(device)
    tower.eval()
    reader = ReportingReader(model, processor)
    encoders = build_dup_reads(
        reads,
        model,
        tower,
        base,
        label_sets,
        args.predictor,
        initial_read=args.initial_read,
        episode_frames=args.episode_frames,
        allow_sensor_transfer=args.allow_sensor_transfer,
    )
    actual_runtime = resolve_runtime(
        args.runtime, device, encoders, compiled_flow=args.compiled_flow
    )
    results: dict[str, list[dict]] = {read: [] for read in reads}
    failures: list[dict] = []
    flow = contextlib.nullcontext()
    if args.compiled_flow:
        from ocula.runtime.flow import optimized_flow

        flow = optimized_flow()
    with (
        flow as compiled,
        inference_execution(actual_runtime, encoders) as execution,
        memoize_geometry(execution.raster_plan) as forget,
    ):
        for video in videos[rank::world]:
            forget()
            try:
                media_root = getattr(args, "media_root", None)
                if media_root is None:
                    per_video = score_video(video, reads, reader, execution.encoders)
                else:
                    per_video = score_video(
                        video, reads, reader, execution.encoders, media_root=media_root
                    )
            except Exception as error:  # preserve the common roster in accuracy and mark incomplete
                failures.append(
                    dict(
                        bench=video["bench"],
                        video=video["video_id"],
                        question_uids=[r["question_uid"] for r in video["records"]],
                        error=f"{type(error).__name__}: {error}",
                    )
                )
                continue
            for read, rows in per_video.items():
                results[read].extend(rows)
        if compiled is not None:
            execution.metadata["compiled_flow"] = compiled.stats
    runtime = dict(
        requested=args.runtime, name=actual_runtime, ranks=gather([execution.metadata], world)
    )
    return Scoring(encoders, results, gather(failures, world), runtime, base, vision_lora)


def write_reports(args, reads: dict, videos, scoring: Scoring, rank, world) -> None:
    """Each read's rows gathered from every rank, one read at a time, and its report written on
    rank 0 (`.incomplete.json` when a video failed)."""
    for read, (frames_spec, pixels, spec, side) in reads.items():
        rows = gather(scoring.rows[read], world)
        if rank:
            continue
        _encoder, settings, placements, kind = scoring.encoders[read]
        extra = dict(sensor=asdict(settings.sensor), vision_lora=scoring.vision_lora)
        extra["read_protocol"] = read_protocol_receipt(
            placements if isinstance(placements, Loop) else None,
            settings.sensor,
            kind=kind,
            initial_read=settings.initial_read,
            episode_frames=settings.episode_frames,
        )
        compression = read_compression(read)
        if compression is not None:
            extra["compression"] = dict(version=COMPRESS_VERSION, spec=str(compression))
        if kind in args.predictor:
            target = args.predictor[kind]
            extra["predictor"] = dict(
                name=kind,
                spec=target,
                checkpoint_sha256=None if control_target(target) is not None else file_hash(target),
                loop_chunk=args.episode_frames,
            )
        summary = fixed_denominator_summary(rows, videos)
        report = dict(
            read=read,
            mode="pair",
            frames=frames_spec,
            pixels=pixels,
            source_short_side=side,
            reader_read=spec,
            learned_sensor_transfer_allowed=args.allow_sensor_transfer,
            manifest=str(args.manifest.resolve()),
            manifest_sha256=file_hash(args.manifest),
            weights=args.weights,
            weights_identity=scoring.weights_identity,
            execution_runtime=scoring.runtime,
            label_sets={k: dict(path=v, sha256=file_hash(v)) for k, v in args.label_set.items()},
            videos=len(videos),
            failures=scoring.failures,
            complete=not scoring.failures,
            summary=summary,
            scores=rows,
            **extra,
        )
        text = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        name = f"{read_name(read)}{'.incomplete' if scoring.failures else ''}.json"
        atomic_write(args.out / name, (text + "\n").encode("utf-8"))
        print(read_name(read), json.dumps(summary)[:300], flush=True)


def main() -> None:
    """Score benchmark reads on CUDA or single-process CPU."""
    args = parse_args()
    reads = {read: parse_read(read) for read in args.reads}
    label_sets = {name: load_labels(path) for name, path in args.label_set.items()}
    videos = [json.loads(line) for line in args.manifest.read_text().splitlines() if line]
    if args.limit:
        videos = videos[: args.limit]
    validate_manifest(videos)
    rank, world, device = init_distributed(allow_cpu=True)
    if args.runtime == "fast":
        resolve_runtime(args.runtime, device, {}, compiled_flow=args.compiled_flow)
    if rank == 0:
        prepare_run_dir(args.out, resume=False)
    if world > 1:
        torch.distributed.barrier()
    scoring = score_manifest(args, reads, label_sets, videos, rank, world, device)
    write_reports(args, reads, videos, scoring, rank, world)
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if scoring.failures:
        raise SystemExit(
            "incomplete evaluation: see failures and fixed-denominator coverage in reports"
        )


if __name__ == "__main__":
    main()
