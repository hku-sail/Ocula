"""Numeric goldens of the Reader and Predictor training recipes and the evaluator's pair reads,
on the tiny CPU fixtures (conftest.py, fakes.py): every logged update (losses, gradient norms,
reads), the final trainable-parameter sums, and the predictions and option log-probabilities of
development and evaluation reads.

The expected values (data/recipe_golden.json) are written by these tests, never by hand: after a
deliberate numeric change, rerun with RECIPE_GOLDEN_RECORD=1 and review the diff. Floats match to
rtol 1e-6 (atol 0), everything else exactly: AVX2 instead of AVX-512 kernels moved them by at most
4e-7.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import av
import numpy as np
import torch

from ocula.data.acquisition import Clip
from ocula.data.eval_protocol import decodable
from ocula.data.labels import GazeLabel
from ocula.data.pairs import pair_contract
from ocula.data.source_clock import inspect_video
from ocula.models.geometry import SensorConfig
from ocula.models.predictor import HEAD_MODULES
from ocula.rollout import AcquisitionLoop
from ocula.training import predictor as predictor_training
from ocula.training import reader as reader_training
from ocula.training.predictor_eval import PredictorDev
from scripts import evaluate
from scripts.data.derive_warp_placements import derive_row
from tests import fakes
from tests.fakes import cpu_run

EXPECTED = Path(__file__).parent / "data" / "recipe_golden.json"
RECORD = os.environ.get("RECIPE_GOLDEN_RECORD") == "1"


def flat(value, path=""):
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in flat(item, f"{path}/{key}").items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in flat(item, f"{path}/{i}").items()}
    return {path: value}


def compact(value, depth=0):
    """JSON with everything below the third level on one line."""
    if depth == 3 or not isinstance(value, (dict, list)) or not value:
        return json.dumps(value, sort_keys=True)
    pad = " " * (depth + 1)
    if isinstance(value, dict):
        items = [f"{pad}{json.dumps(k)}: {compact(v, depth + 1)}" for k, v in sorted(value.items())]
    else:
        items = [pad + compact(v, depth + 1) for v in value]
    brackets = "{}" if isinstance(value, dict) else "[]"
    return brackets[0] + "\n" + ",\n".join(items) + "\n" + " " * depth + brackets[1]


def check(name: str, observed: dict, rtol: float = 1e-6) -> None:
    """`observed` against its recorded section, or recorded with RECIPE_GOLDEN_RECORD=1."""
    observed = json.loads(json.dumps(observed))
    golden = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
    if RECORD:
        golden[name] = observed
        EXPECTED.write_text(compact(golden) + "\n")
        return
    actual, expected = flat(observed), flat(golden[name])
    assert actual.keys() == expected.keys(), name
    floats = [k for k, v in expected.items() if isinstance(v, float)]
    exact = {k: v for k, v in expected.items() if k not in floats}
    assert {k: actual[k] for k in exact} == exact, name
    a, e = (torch.tensor([d[k] for k in floats], dtype=torch.float64) for d in (actual, expected))
    bad = [k for k, x, y in zip(floats, a, e) if not torch.isclose(x, y, rtol=rtol, atol=0)]
    torch.testing.assert_close(a, e, rtol=rtol, atol=0, msg=lambda m: f"{name} {bad[:5]}\n{m}")


def logged(out: Path) -> list[dict]:
    log = next(out.glob("train_rank0*.jsonl"))
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    volatile = ("seconds", "compute_seconds", "gpu_peak_bytes")
    return [{k: v for k, v in r.items() if k not in volatile} for r in rows]


def sums(state: dict, group) -> dict:
    """Float64 sum of absolute values per group. The adapter's signed sum cancels to 1/400 of it,
    and AVX2 kernels moved it by 1e-4."""
    out = {}
    for name in sorted(state):
        out[group(name)] = out.get(group(name), 0.0) + float(state[name].double().abs().sum())
    return out


# ---------------------------------------------------------------- Reader training recipe


def reader_entry(source, video, frames, questions):
    uid = f"{source}:{video}"
    options = ["A. red", "B. blue", "C. green"]
    records = [
        dict(
            question_uid=f"{uid}:{k}",
            question_role="train",
            question=f"Which colour {k}?",
            options=options,
            answer="ABC"[k % 3],
        )
        for k in range(questions)
    ]
    clock = [dict(frame_index=3 * i, pts=round(0.3 * i, 6)) for i in range(frames)]
    config = dict(reader_stride=1, observation_dt=0.3)
    plan = dict(config=config, selected=clock, reader_indices=list(range(frames)))
    return dict(video=[source, video], parent=uid, source=source, records=records, plan=plan)


def reader_clip(entry, **_):
    rows = [entry["plan"]["selected"][i] for i in entry["plan"]["reader_indices"]]
    seed = int(hashlib.sha256("/".join(entry["video"]).encode()).hexdigest()[:8], 16)
    generator, shape = torch.Generator().manual_seed(seed), (3, 64, 96)
    frames = [torch.randint(0, 256, shape, generator=generator, dtype=torch.uint8) for _ in rows]
    stamps, numbers = [r["pts"] for r in rows], [r["frame_index"] for r in rows]
    return Clip(frames, stamps, numbers, entry["records"])


def placement_ledger(entries, path: Path, chunk: int) -> None:
    """Random placements on each entry's pair clock, derived to centre-warp resets."""
    with path.open("w") as out:
        for entry in entries:
            contract = pair_contract(entry, chunk)
            seed = 7 * len(entry["video"][1]) + len(entry["records"])
            generator = torch.Generator().manual_seed(seed)
            frames = {}
            for index, number in enumerate(contract["reader_frame_numbers"]):
                if index % chunk:
                    x, y = torch.rand(2, generator=generator, dtype=torch.float64).tolist()
                    frames[str(number)] = dict(x=round(x, 4), y=round(y, 4), g=0.0)
                else:
                    frames[str(number)] = dict(g=1.0)
            row = dict(video=entry["video"], trajectory_contract=contract, frames=frames)
            out.write(json.dumps(derive_row(row, entry)) + "\n")


def test_reader_recipe_updates_dev_reads_and_adapter(tiny_qwen, tmp_path, monkeypatch):
    """qa_complete on native pairs, centre-warp placements with random augmentation and a plain
    LoRA: two updates with DEV reads at steps 0 and 2."""
    model, processor = tiny_qwen
    fit = [reader_entry("a", "v0", 6, 3), reader_entry("a", "v1", 5, 2)]
    fit.append(reader_entry("b", "v0", 6, 3))
    dev = [reader_entry("a", "d0", 6, 2), reader_entry("b", "d0", 4, 2)]
    splits = dict(fit=fit, reader_fit_dev=dev)
    manifest = dict(manifest_sha256="golden-reader", fit=fit, splits=splits)
    placement_ledger(fit, tmp_path / "fit.jsonl", 2)
    placement_ledger(dev, tmp_path / "dev.jsonl", 2)
    cpu_run(monkeypatch)
    monkeypatch.setattr(reader_training, "load_acquisition_manifest", lambda *_: manifest)
    monkeypatch.setattr(reader_training, "clock_contract", lambda *_, **__: {})
    monkeypatch.setattr(reader_training, "load_acquisition_entry", reader_clip)
    monkeypatch.setattr(reader_training, "load_qwen3", lambda *_: (model, processor))
    monkeypatch.setattr(reader_training, "weights_identity", lambda *_: "tiny")
    monkeypatch.setattr(reader_training, "WARP_FRAME", (64, 96))
    labels = str(tmp_path / "dev.jsonl")
    config = reader_training.ReaderConfig(
        manifest="unused",
        weights="unused",
        sources=("a", "b"),
        initial_read="centre_warp",
        batch_videos=2,
        questions=2,
        sensor=SensorConfig(pixels=2048, alpha=0.60, radius=0.1),
        vision_lora_rank=4,
        vision_lora_alpha=8,
        lr_vision=1e-3,
        warmup_steps=1,
        trajectory_labels=str(tmp_path / "fit.jsonl"),
        trajectory_sources=("a", "b"),
        trajectory_chunk=2,
        trajectory_random_probability=0.5,
        save_every=1,
        eval_every=2,
        eval_at_start=True,
        eval_split="reader_fit_dev",
        eval_reads=(
            dict(name="warp_043", alpha=0.43, trajectory=True, label_set=labels),
            dict(name="warp_060", alpha=0.60, trajectory=True, label_set=labels),
        ),
    )
    out = tmp_path / "run"
    reader_training.train_reader(config, out, stop_after=2)
    adapter = torch.load(out / "vision_lora_step0000002.pt", weights_only=True)["state"]
    dev = {s: json.loads((out / f"dev_step{s:07d}.json").read_text())["scores"] for s in (0, 2)}
    lora = sums(adapter, lambda name: "lora_A" if "lora_A" in name else "lora_B")
    check("reader", dict(updates=logged(out), dev=dev, adapter=lora))


# ---------------------------------------------------------------- Predictor training recipe


def test_predictor_recipe_updates_dev_and_model(tmp_path, monkeypatch):
    """ranked_set candidates, teacher forcing .5 decaying to 0 over 3 updates, hflip .5 and cycle
    windows (one legal start here) on the fake encoder: six updates with autonomous DEV at steps
    0, 2, 4 and 6."""
    manifest, labels = fakes.release(tmp_path)
    candidates = tmp_path / "candidates.jsonl"
    frames = {
        "27": [[0.3, 0.3, 5, 0], [0.6, 0.2, 4, 1], [0.8, 0.9, 2, 0]],
        "36": [[0.7, 0.6, 5, 0], [0.2, 0.3, 4, 1]],
        "45": [[0.5, 0.2, 5, 1]],
    }
    candidates.write_text(json.dumps(dict(video=["perception_test", "v"], frames=frames)) + "\n")
    clock = [dict(frame_index=n, pts=t) for n, t in zip(fakes.NUMBERS, fakes.STAMPS)]
    plan = dict(selected=clock, reader_indices=list(range(len(clock))))
    videos = [("a", "v0"), ("a", "v1")]
    entries = [
        dict(source="a", video=list(v), parent=f"p{i}", source_contract=dict(media=str(i)))
        for i, v in enumerate(videos)
    ]
    for entry in entries:
        entry["plan"] = plan
    dev = PredictorDev(
        entries,
        {video: {36: GazeLabel(0.7, 0.6)} for video in videos},
        {video: {36: [(0.7, 0.6, 5, 0), (0.2, 0.3, 4, 1)]} for video in videos},
        dict(files=dict(dev_manifest="frozen")),
    )

    def window(*_, **__):
        return Clip(fakes.frames(6), list(fakes.STAMPS), list(fakes.NUMBERS), [])

    def build(*_):
        model, encoder = fakes.gaze_predictor(), fakes.FakeEncoder()
        return AcquisitionLoop(model, encoder, nominal_dt=0.6, initial_read="centre_warp")

    def clock_contract(*_, **__):
        return dict(nominal_dt=0.3)

    cpu_run(monkeypatch)
    monkeypatch.setattr(predictor_training, "load_acquisition_manifest", lambda *_: manifest)
    monkeypatch.setattr(predictor_training, "clock_contract", clock_contract)
    monkeypatch.setattr(predictor_training, "load_acquisition_window", window)
    monkeypatch.setattr(predictor_training, "build_predictor", build)
    monkeypatch.setattr(predictor_training, "load_predictor_dev", lambda *_: dev)
    config = predictor_training.PredictorConfig(
        manifest="unused",
        weights="unused",
        labels=str(labels),
        candidates=str(candidates),
        sources=("perception_test",),
        steps=6,
        batch_videos=1,
        initial_read="centre_warp",
        window_sampling="cycle",
        nominal_dt=0.6,
        pair_teacher_forcing=0.5,
        pair_teacher_forcing_final=0.0,
        pair_teacher_forcing_decay_steps=3,
        hflip=0.5,
        candidate_objective="ranked_set",
        sft_routing_target="cell",
        eval_at_start=True,
        eval_every=2,
        save_every=1,
        keep_checkpoints=2,
        dev_manifest="unused",
        dev_labels="unused",
        dev_candidates="unused",
    )
    out = tmp_path / "run"
    predictor_training.train_predictor(config, out)
    state = torch.load(out / "last.pt", weights_only=True)["state_dict"]
    reports = sorted((out / "eval").glob("step*.json"))
    dev = {int(p.stem[4:]): json.loads(p.read_text())["macro"] for p in reports}
    predictor_sums = sums(state, lambda n: "head" if n.split(".")[0] in HEAD_MODULES else "shared")
    check("predictor", dict(updates=logged(out), dev=dev, predictor=predictor_sums))


# ---------------------------------------------------------------- pair reads of the evaluator

PROTOCOL = "pair:0.3s@256:16384"
READS = {
    "uniform": PROTOCOL,
    "replay": f"{PROTOCOL}|replay:0.43:0.1",
    "ocula": f"{PROTOCOL}|ocula:0.43:0.1",
    "random": f"{PROTOCOL}|random:0.43:0.1",
    "x2.pool2": f"{PROTOCOL}#x2.pool2",
    "x2.divprune25": f"{PROTOCOL}#x2.divprune25",
}
EPISODE = 4  # v0's 5 pairs are episodes of 4 and 1, v1's 6 (an odd tail) of 4 and 2
VIDEOS = {"v0": 82, "v1": 98}  # source frames at 30 fps


def write_video(path: Path, frames: int, seed: int) -> None:
    """Textured 72x128 mpeg4: colour blocks, drifting ramps and a moving square, so warps,
    placements and token selection change what the reader sees."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, size=(10, 17, 3), dtype=np.uint8)
    blocks = np.kron(blocks, np.ones((8, 8, 1), dtype=np.uint8))[:72, :128].astype(np.int64)
    yy, xx = np.mgrid[0:72, 0:128]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 128, 72, "yuv420p"
        for i in range(frames):
            image = blocks.copy()
            image[..., 0] += xx * 2 + i * 5
            image[..., 1] += yy * 3 - i * 3
            cx, cy = (10 + 3 * i + 7 * seed) % 128, (8 + 2 * i + 5 * seed) % 72
            image[max(0, cy - 6) : cy + 6, max(0, cx - 6) : cx + 6, 2] = 250
            frame = av.VideoFrame.from_ndarray((image % 256).astype(np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def questions(video: str, k: int) -> list[dict]:
    asked = [
        ("What colour is the moving square?", ["A. red", "B. green", "C. blue", "D. yellow"]),
        ("Which way does the square move?", ["A. left", "B. right", "C. up"]),
    ]
    return [
        dict(
            question_uid=f"golden/{video}/q{i}",
            question=question,
            options=options,
            answer="ABCD"[(k + i) % len(options)],
            task_type="mcq",
            meta={},
        )
        for i, (question, options) in enumerate(asked)
    ]


def placements(video: str, path: Path) -> dict:
    """Every source frame placed by a hash of its number; each episode's first pair at the centre."""
    pts = inspect_video(str(path))["pts"]
    firsts = evaluate.sample_frames(pts, decodable(pts), PROTOCOL.split(":")[1])[0::2]
    frames = {}
    for number in range(len(pts)):
        digest = hashlib.sha256(f"{video}/{number}".encode()).digest()
        x, y = (round(0.1 + 0.8 * int.from_bytes(digest[k : k + 4]) / 2**32, 4) for k in (0, 4))
        reset = number in firsts[0::EPISODE]
        frames[str(number)] = dict(x=0.5, y=0.5, g=0.0) if reset else dict(x=x, y=y, g=0.0)
    return dict(video=["golden", video], parent=f"golden:{video}", frames=frames)


def predictor_checkpoint(model, processor, path: Path, monkeypatch) -> None:
    """A Predictor built as training builds one, weights drawn per parameter name (a fresh routing
    head is zero and would always pick the first cell)."""
    monkeypatch.setattr(predictor_training, "load_qwen3", lambda *_: (model, processor))
    monkeypatch.setattr(predictor_training, "weights_identity", lambda *_: "tiny")
    config = predictor_training.PredictorConfig(
        manifest="unused",
        weights="unused",
        sensor=SensorConfig(pixels=16384, alpha=0.43, radius=0.1),
        initial_read="centre_warp",
        nominal_dt=0.6,
        tap_blocks=(2, 1),
        predictor_dim=32,
        predictor_heads=4,
        memory_slots=2,
    )
    loop = predictor_training.build_predictor(config, torch.device("cpu"))
    with torch.no_grad():
        for module_name, module in loop.predictor.named_modules():
            for name, parameter in module.named_parameters(recurse=False):
                seed = int(hashlib.sha256(f"{module_name}.{name}".encode()).hexdigest()[:15], 16)
                generator = torch.Generator().manual_seed(seed)
                noise = torch.randn(parameter.shape, dtype=torch.float64, generator=generator)
                if isinstance(module, torch.nn.LayerNorm):
                    noise = (name == "weight") + 0.1 * noise
                elif parameter.ndim >= 2:
                    noise = noise / parameter[0].numel() ** 0.5
                else:
                    noise = 0.1 * noise
                parameter.copy_(noise)
    contract, state = loop.contract(), loop.predictor.state_dict()
    kind = predictor_training.CHECKPOINT_KIND
    torch.save(dict(kind=kind, contract=contract, state_dict=state), path)


def test_pair_reads_predictions_option_logprobs_and_predictor_reads(
    tiny_qwen, tmp_path, monkeypatch
):
    """uniform, label replay, the closed-loop predictor, seededrandom:47, x2.pool2 and
    x2.divprune25 in one evaluator call on two videos, episodes of four pairs."""
    model, processor = tiny_qwen
    manifest, labels = tmp_path / "manifest.jsonl", tmp_path / "placements.jsonl"
    rows, ledger = [], []
    for k, (video, count) in enumerate(VIDEOS.items()):
        path = tmp_path / f"{video}.mp4"
        write_video(path, count, k)
        records = questions(video, k)
        rows.append(dict(bench="golden", video_id=video, media=str(path), records=records))
        ledger.append(placements(video, path))
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    labels.write_text("".join(json.dumps(row) + "\n" for row in ledger))
    checkpoint = tmp_path / "ocula.pt"
    predictor_checkpoint(model, processor, checkpoint, monkeypatch)
    rollouts, rollout = [], AcquisitionLoop.rollout

    def recorded(loop, frames, stamps, *args, **kwargs):
        trajectory = rollout(loop, frames, stamps, *args, **kwargs)
        rollouts.append([[*step.fixation, step.fovea, step.tokens] for step in trajectory.steps])
        return trajectory

    monkeypatch.setattr(AcquisitionLoop, "rollout", recorded)
    monkeypatch.setattr(evaluate, "init_distributed", lambda *_, **__: (0, 1, torch.device("cpu")))
    monkeypatch.setattr(evaluate, "load_qwen3", lambda *_: (model, processor))
    monkeypatch.setattr(evaluate, "weights_identity", lambda *_: "tiny")
    out = tmp_path / "eval"
    flags = f"--weights unused --initial-read centre_warp --episode-frames {EPISODE}".split()
    paths = ["--manifest", str(manifest), "--out", str(out), "--label-set", f"replay={labels}"]
    predictors = ["--predictor", f"ocula={checkpoint}", "--predictor", "random=seededrandom:47"]
    argv = ["evaluate.py", *flags, *paths, *predictors, "--reads", *READS.values()]
    monkeypatch.setattr(sys, "argv", argv)
    evaluate.main()
    reports = [json.loads(p.read_text()) for p in out.glob("*.json")]
    scores = {
        report["read"]: sorted(report["scores"], key=lambda r: r["uid"]) for report in reports
    }
    keys = ("uid", "prediction", "option_logp_exact", "visual_tokens", "observation_visual_tokens")
    observed = {
        name: [{k: r[k] for k in keys} for r in scores[read]] for name, read in READS.items()
    }
    check("pair_reads", dict(observed, ocula_rollouts=rollouts))
