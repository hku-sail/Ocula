"""Gaze adaptation, paired reloading and resume on CPU."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ocula.config import load_config
from ocula.models.lora import load_vision_lora
from ocula.models.predictor import GazePredictorConfig
from ocula.models.tower import FoveatedTower
from ocula.robotics.adaptation import AdaptationConfig, initialize, train
from ocula.robotics.contracts import CAMERAS, resolve_export_pair
from ocula.robotics.data import GazeDataset, decode
from ocula.training.predictor import loop_from_checkpoint
from tests.fakes import write_video


def tiny_config():
    return AdaptationConfig(
        steps=3,
        global_batch=2,
        source_hw=(64, 64),
        input_resize_hw=(96, 96),
        sensor_pixels=4096,
        vision_blocks=(1,),
        tap_blocks=(1, 0),
        rank=2,
        lora_alpha=4,
        eval_every=2,
        save_every=1,
    )


def tiny_adaptation(backbone):
    torch.manual_seed(47)
    predictor = GazePredictorConfig(
        feature_dim=64, dim=16, heads=2, frequencies=2, memory_slots=2, visit_grid=4
    )
    return initialize(backbone, "tiny", tiny_config(), predictor_config=predictor)


def tiny_manifest(tmp_path):
    write_video(tmp_path / "camera.mp4", frames=19, size=64)
    rows = []
    for split in ("Clean", "Randomized"):
        for i, subset in enumerate(("train", "val")):
            cameras = {
                name: dict(
                    video="camera.mp4",
                    frames={"9": dict(x=0.3 + 0.12 * j, y=0.5), "18": dict(x=0.6, y=0.42)},
                )
                for j, name in enumerate(CAMERAS)
            }
            del cameras[CAMERAS[1]]["frames"]["18"]
            rows.append(
                dict(
                    task="lift_pot",
                    episode_index=i,
                    split=split,
                    gaze_split=subset,
                    complete_camera_parent=True,
                    length=19,
                    cameras=cameras,
                )
            )
    path = tmp_path / "gaze_manifest.json"
    path.write_text(json.dumps(dict(data_root=".", trajectories=dict(path="gaze.jsonl"))))
    (tmp_path / "gaze.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_manifest_and_recipe(tmp_path):
    cfg = load_config(AdaptationConfig, Path("configs/robotics/gaze_adaptation.yaml"))
    assert cfg == AdaptationConfig(num_workers=4)
    assert cfg.schedule(0) == ("warmup", 0.5, 3e-5)
    assert cfg.schedule(300)[0] == "joint"
    assert cfg.schedule(2700) == ("calibration", 0.0, 1e-5)
    assert cfg.schedule(2999)[2] == pytest.approx(1e-6)
    manifest = tiny_manifest(tmp_path)
    dataset = GazeDataset(manifest)
    batch = dataset.sample(cfg, 1)
    assert sum(w.episode.split == "Clean" for w in batch) == 8
    assert batch[0].frames == (0, 9, 18)
    assert len(list(batch[0].views(tiny_config()))) == 3
    with pytest.raises(ValueError, match="source dimensions"):
        decode(tmp_path / "camera.mp4", [0], (72, 96), (96, 96))
    with pytest.raises(ValueError, match="missing source frames"):
        decode(tmp_path / "camera.mp4", [19], (64, 64), (96, 96))
    paths = tmp_path / "gaze.jsonl"
    paths.write_text(paths.read_text().replace('"y": 0.5', '"y": 2.5'))
    with pytest.raises(ValueError, match="gaze label"):
        GazeDataset(manifest)


def test_weighted_loss_and_gradients(tiny_qwen, tmp_path):
    from ocula.robotics.adaptation import camera_rollout

    model = tiny_adaptation(tiny_qwen[0])
    opt = model.optimizer()
    assert [(g["name"], g["lr"]) for g in opt.param_groups] == [
        ("predictor", 3e-5),
        ("vision", 3e-6),
        ("calibration", 1e-5),
    ]
    batch = GazeDataset(tiny_manifest(tmp_path)).sample(model.config, 1)[:1]
    terms = []
    for name, frames, targets in batch[0].views(model.config):
        loss, _ = camera_rollout(
            model.loop,
            frames,
            targets,
            forcing=0,
            generator=torch.Generator(),
            joint=True,
            source_hw=(64, 64),
        )
        terms.append(loss.sum() * (1.0 if name == CAMERAS[0] else 1.5))
    actual = model(batch, 1)
    assert torch.equal(actual, torch.stack(terms).sum() / 6.5)
    actual.backward()
    grads = [name for name, p in tiny_qwen[0].named_parameters() if p.grad is not None]
    assert grads and all("blocks.1." in name and "lora_" in name for name in grads)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.loop.predictor.parameters()
    )
    model.zero_grad(set_to_none=True)
    model.schedule(opt, 2)
    model(batch, 2).backward()
    assert not any(p.grad is not None for p in model.adapters)
    assert opt.param_groups[1]["lr"] == 0 and opt.param_groups[2]["params"]


def test_adaptation_resume_and_pair(tiny_qwen, tmp_path):
    from copy import deepcopy

    base = tiny_qwen[0]
    dataset = GazeDataset(tiny_manifest(tmp_path))
    expected = tiny_adaptation(deepcopy(base))
    expected.config = replace(expected.config, num_workers=2)
    train(expected, dataset, tmp_path / "full")
    out = tmp_path / "resume"
    train(tiny_adaptation(deepcopy(base)), dataset, out, stop_after=1)
    model = tiny_adaptation(deepcopy(base))
    train(model, dataset, out, resume=True)
    for name, tensor in expected.state_dict().items():
        assert torch.equal(tensor, model.state_dict()[name]), name
    for tag in ("best", "final"):
        reader, predictor, transfer = resolve_export_pair(out / "EXPORTS.json", tag)
        assert transfer["vision_blocks"] == [1]
        target = deepcopy(base)
        load_vision_lora(target, reader, merge=False)
        restored, payload = loop_from_checkpoint(
            predictor,
            target,
            FoveatedTower(target.model.visual),
            device="cpu",
            allow_repeated_single=True,
        )
        assert all(v.dtype == torch.float32 for v in payload["state_dict"].values())
        assert str(tmp_path) not in json.dumps(payload["contract"])
        for k, v in restored.predictor.state_dict().items():
            assert torch.equal(v, payload["state_dict"][k])
            if tag == "final":
                assert torch.equal(v, model.loop.predictor.state_dict()[k])
    model.config = replace(model.config, seed=49)
    with pytest.raises(ValueError, match="resume changed"):
        train(model, dataset, out, resume=True)


def test_copy_initialization(tiny_qwen, tmp_path):
    from copy import deepcopy

    from ocula.models.lora import save_vision_lora
    from ocula.models.qwen3 import NATIVE_PAIR
    from ocula.training.predictor import CHECKPOINT_KIND
    from ocula.utils import file_hash

    base = tiny_qwen[0]
    model = tiny_adaptation(deepcopy(base))
    loop = model.loop
    reader = tmp_path / "vision_lora.pt"
    save_vision_lora(
        loop.encoder.model,
        reader,
        dict(rank=2, alpha=4, base_identity="tiny", contract=dict(pair_input="copy_first")),
    )
    contract = loop.contract()
    contract["encoder"].update(observation_unit=NATIVE_PAIR, vision_lora_id=file_hash(reader))
    torch.save(
        dict(kind=CHECKPOINT_KIND, contract=contract, state_dict=loop.predictor.state_dict()),
        tmp_path / "predictor.pt",
    )
    cfg = replace(model.config, sensor_pixels=8192)
    restored = initialize(deepcopy(base), "tiny", cfg, tmp_path)
    assert restored.loop.encoder.sensor.pixels == 8192
    assert all(
        torch.equal(p, restored.loop.predictor.get_parameter(k))
        for k, p in loop.predictor.named_parameters()
    )
    with pytest.raises(ValueError, match="Copy base"):
        initialize(deepcopy(base), "other", cfg, tmp_path)


def test_exact_avcc_windows(tmp_path):
    import av
    import numpy as np
    from PIL import Image

    from ocula.robotics.data import _avcc_frames, _slice_kind

    path = tmp_path / "ordered.mp4"
    rng = np.random.default_rng(8)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=15)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        stream.thread_count = 1
        stream.options = {
            "x264-params": "keyint=24:min-keyint=24:scenecut=0:bframes=3:b-adapt=0:threads=1"
        }
        for i in range(190):
            pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
            pixels[:16] = i
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        reference = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        width = (stream.codec_context.extradata[4] & 3) + 1
        kinds = [_slice_kind(p, width) for p in container.demux(stream)]
        assert "disposable" in kinds and kinds.count("idr") > 1
    for rows in (list(range(0, 136, 9)), [189, 135, 144, 145, 154, 162, 171, 180, 189]):
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            assert _avcc_frames(container, stream, set(rows)) is not None
        for size in (64, 96):
            expected = np.stack(
                [
                    np.asarray(
                        Image.fromarray(reference[i]).resize((size, size), Image.Resampling.BICUBIC)
                    )
                    for i in rows
                ]
            )
            actual = decode(path, rows, (64, 64), (size, size))
            assert torch.equal(actual, torch.from_numpy(expected).permute(0, 3, 1, 2))


@pytest.mark.parametrize("bad", ["0", "8", "10"])
def test_invalid_gaze_tick(tmp_path, bad):
    manifest = tiny_manifest(tmp_path)
    records = tmp_path / "gaze.jsonl"
    records.write_text(records.read_text().replace('"9":', f'"{bad}":'))
    with pytest.raises(ValueError, match="gaze label"):
        GazeDataset(manifest)


def test_validation_and_stop_request(tiny_qwen, tmp_path):
    import signal

    from ocula.robotics.adaptation import evaluate

    model = tiny_adaptation(tiny_qwen[0])

    class Interrupt(GazeDataset):
        def batch(self, step, **kwargs):
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(handler)
            signal.raise_signal(signal.SIGTERM)
            return super().batch(step, **kwargs)

    dataset = Interrupt(tiny_manifest(tmp_path))
    predictor = model.loop.predictor
    modes = []
    hook = predictor.register_forward_pre_hook(lambda module, inputs: modes.append(module.training))
    try:
        score = evaluate(model, dataset, 0, 1)
        assert modes and not any(modes) and predictor.training
        assert score == round(score, 2)
        with pytest.raises(ValueError, match="no valid gaze points"):
            evaluate(model, dataset, 100, 1)
        assert predictor.training
    finally:
        hook.remove()
    out = tmp_path / "stop"
    model.config = replace(model.config, save_every=3)
    previous = signal.getsignal(signal.SIGTERM)
    train(model, dataset, out)
    assert signal.getsignal(signal.SIGTERM) == previous
    assert torch.load(out / "last.pt", map_location="cpu", weights_only=True)["step"] == 1
    assert "final" not in json.loads((out / "EXPORTS.json").read_text())


@pytest.mark.parametrize("boundary", [2, 3])
def test_resume_pending_evaluation(tiny_qwen, tmp_path, monkeypatch, boundary):
    import signal

    from ocula.robotics import adaptation

    model = tiny_adaptation(tiny_qwen[0])
    model.config = replace(model.config, steps=3, eval_every=2, num_workers=0)

    class Interrupt(GazeDataset):
        def batch(self, step, **kwargs):
            if step + 1 == boundary:
                signal.raise_signal(signal.SIGTERM)
            return super().batch(step, **kwargs)

    calls = []

    def score(*args):
        calls.append(len(calls))
        return 10 - len(calls)

    monkeypatch.setattr(adaptation, "evaluate", score)
    data = Interrupt(tiny_manifest(tmp_path))
    out = tmp_path / "pending"

    def state():
        return torch.load(out / "last.pt", map_location="cpu", weights_only=True)

    train(model, data, out)
    assert state()["step"] == boundary and not state()["evaluated"]
    before = len(calls)
    train(model, data, out, resume=True, stop_after=boundary)
    assert len(calls) == before + 1
    exports = json.loads((out / "EXPORTS.json").read_text())
    assert exports["best"]["step"] == boundary
    assert ("final" in exports) == (boundary == model.config.steps)
    assert state()["evaluated"] and state()["best"] == 10 - len(calls)
    train(model, data, out, resume=True, stop_after=boundary)
    assert len(calls) == before + 1


def test_validation_limits_randomized_episodes_per_task(tmp_path):
    manifest = tiny_manifest(tmp_path)
    path = tmp_path / "gaze.jsonl"
    lines = path.read_text().splitlines()
    with path.open("a") as stream:
        for i, partition in enumerate(("dev", "test"), 2):
            for row in (lines[1], lines[3]):
                extra = dict(json.loads(row), episode_index=i, gaze_split=partition)
                print(json.dumps(extra), file=stream)
    validation = GazeDataset(manifest).validation
    assert [w.episode.index for w in validation["Clean"]] == [1, 2, 3]
    assert [w.episode.index for w in validation["Randomized"]] == [1, 2]


@pytest.mark.parametrize("close", [False, True])
def test_failed_loader_is_never_retried(monkeypatch, close):
    from unittest.mock import MagicMock

    from ocula.robotics.data import step_batches

    batches = MagicMock()
    batches.__iter__.side_effect = lambda: batches
    batches.__next__.side_effect = [1, RuntimeError("worker failed"), 3]
    monkeypatch.setattr(torch.utils.data, "DataLoader", lambda *a, **kw: batches)
    stream = step_batches(int, 0, 10, workers=2, prefetch=3)
    assert next(stream) == 1
    if close:
        stream.close()
    else:
        with pytest.raises(RuntimeError, match="worker failed"):
            next(stream)
    assert batches.__next__.call_count == 2
