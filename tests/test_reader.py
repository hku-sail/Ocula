"""Reader training (ocula.training.reader) on a tiny real Qwen3-VL (fp32, CPU): question-blind
layouts, the losses and whole runs."""

import copy
import json
import signal
from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from ocula import utils
from ocula.data.acquisition import Clip
from ocula.data.labels import GazeLabel
from ocula.data.mcq import answer_token_ids
from ocula.data.pairs import pair_contract
from ocula.models import geometry
from ocula.models.geometry import SensorConfig
from ocula.models.lora import adapter_reads
from ocula.training import reader as training
from ocula.training.reader import (
    ReaderConfig,
    backward_through_tower,
    detached,
    load_placements,
    training_layouts,
)
from scripts.data.derive_warp_placements import derive_row

SENSOR = SensorConfig(pixels=8192, alpha=0.43)


PROMPT = "Which colour? A red B blue C green D yellow."


def clip(count=4):
    generator = torch.Generator().manual_seed(719)
    return Clip(
        frames=[
            torch.randint(256, (3, 384, 704), dtype=torch.uint8, generator=generator)
            for _ in range(count)
        ],
        stamps=[1.2 * i for i in range(count)],
        numbers=[36 * i for i in range(count)],
        records=[dict(question_uid="q", question="Where?", answer="A")],
    )


def config(**kwargs):
    return ReaderConfig(
        manifest="unused.json",
        weights="unused",
        sensor=SensorConfig(pixels=16384, alpha=0.43),
        **kwargs,
    )


def test_the_first_frame_is_uniform_and_later_frames_are_foveated_at_the_centre_or_anywhere():
    layouts, fixations, rows = training_layouts(clip(6), config(), video=("pt", "v"), visit=3)
    assert not layouts[0].fovea and all(lay.fovea for lay in layouts[1:])
    assert fixations[0].tolist() == [0.5, 0.5]
    assert any(f.tolist() == [0.5, 0.5] for f in fixations[1:]) and any(
        f.tolist() != [0.5, 0.5] for f in fixations[1:]
    )
    assert all(row["tokens"] == layouts[0].tokens for row in rows)  # the same budget every frame
    assert [row["frame"] for row in rows] == [36 * i for i in range(6)]


def test_a_uniform_read_draws_the_same_stream_and_reads_every_frame_whole():
    source = clip()
    fovea = training_layouts(source, config(), video=("pt", "v"), visit=0)
    uniform = training_layouts(source, config(), video=("pt", "v"), visit=0, uniform=True)
    assert not any(lay.fovea for lay in uniform[0])
    assert all(row["fixation"] == [0.5, 0.5] and row["alpha"] == 0.0 for row in uniform[2])
    assert [r["tokens"] for r in fovea[2]] == [r["tokens"] for r in uniform[2]]


def test_layouts_never_read_questions_and_follow_only_seed_video_and_visit():
    class NoQuestions:
        @property
        def records(self):
            raise AssertionError("the layouts read the questions")

    source, cfg = clip(), config(centre_probability=0.0)
    guarded: Any = NoQuestions()
    guarded.frames, guarded.stamps, guarded.numbers = source.frames, source.stamps, source.numbers
    first = training_layouts(guarded, cfg, video=("pt", "v"), visit=11)[2]
    torch.manual_seed(837)
    torch.rand(29)  # the global generator does not matter
    changed = deepcopy(source)
    changed.records = [dict(question="Entirely changed", answer="Z")]
    assert training_layouts(changed, cfg, video=("pt", "v"), visit=11)[2] == first
    assert training_layouts(source, cfg, video=("pt", "v"), visit=12)[2] != first


def test_evaluation_reads_at_the_sensor_strength():
    rows = training_layouts(clip(3), config(), video=("vicas", "v"), visit=0)[2]
    assert {row["alpha"] for row in rows if row["fovea"]} == {0.43}


def test_labelled_later_frames_are_read_at_their_gaze_with_the_same_draws():
    shot = clip(4)
    gaze = {
        36: GazeLabel(0.2, 0.8, True),
        0: GazeLabel(0.9, 0.9, True),
        72: GazeLabel(None, None, False),
    }
    plain = training_layouts(shot, config(), video=["v", "1"], visit=0)
    labelled = training_layouts(shot, config(), video=["v", "1"], visit=0, gaze=gaze)
    assert labelled[2][0]["fixation"] == plain[2][0]["fixation"]  # the first frame is whole
    assert labelled[2][1]["fixation"] == pytest.approx([0.2, 0.8])  # frame 36 at its label
    assert [r["fixation"] for r in labelled[2][2:]] == [r["fixation"] for r in plain[2][2:]]
    uniform = training_layouts(shot, config(), video=["v", "1"], visit=0, gaze=gaze, uniform=True)
    assert not any(r["fovea"] for r in uniform[2])


def test_the_contract_holds_the_sensor_a_run_that_loads_it_compares():
    cfg = config()
    contract = cfg.contract()
    assert contract["sensor"] == dict(pixels=16384, alpha=0.43, radius=0.10)
    assert contract["alpha_range"] == [0.43, 0.60]  # the QA strengths
    assert contract["vision_lora"] == dict(rank=32, alpha=64)
    assert adapter_reads(contract, replace(cfg.sensor, alpha=0.5))
    assert not adapter_reads(contract, replace(cfg.sensor, alpha=0.26))
    assert not adapter_reads(contract, replace(cfg.sensor, pixels=32768))
    assert config(vision_lora_rank=16).contract()["vision_lora"] == dict(rank=16, alpha=64)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trajectory_labels": "ledger.jsonl"},
        {"trajectory_random_probability": 0.2},
        {"initial_read": "center_warp"},
    ],
)
def test_invalid_configurations_are_rejected(kwargs):
    with pytest.raises(ValueError):
        config(**kwargs)


def test_question_by_question_backward_through_detached_tokens_is_one_backward(
    tiny_stack, tiny_qwen
):
    encoder, reader = tiny_stack
    model, processor = tiny_qwen
    model.requires_grad_(False)
    visual = model.model.visual.requires_grad_()
    ids = answer_token_ids(processor.tokenizer, tuple("ABCD"))
    prompts = [PROMPT, "Where is it? A left B right C top D bottom."]
    frames = [torch.stack([f, f]) for f in clip(2).frames]
    layouts = [
        encoder.layout(f.shape[-2:], torch.tensor([0.3, 0.7]), k > 0) for k, f in enumerate(frames)
    ]
    fixations = [torch.tensor([0.3, 0.7])] * 2

    def loss(observations, prompt, target):
        logits = reader.option_logits(observations, [0.0, 1.2], prompt, ids)
        return F.cross_entropy(logits[None], torch.tensor([target]))

    observations = encoder.encode_frames(frames, layouts, fixations, taps=False)
    total = sum(loss(observations, p, t) for p, t in zip(prompts, (1, 3)))
    assert isinstance(total, torch.Tensor)
    (total / 2).backward()
    direct = {n: p.grad.clone() for n, p in visual.named_parameters() if p.grad is not None}
    visual.zero_grad()
    observations = encoder.encode_frames(frames, layouts, fixations, taps=False)
    leaves = detached(observations)
    for prompt, target in zip(prompts, (1, 3)):
        (loss(leaves, prompt, target) / 2).backward()
    backward_through_tower(observations, leaves)
    assert direct
    for name, grad in direct.items():
        torch.testing.assert_close(
            dict(visual.named_parameters())[name].grad, grad, atol=1e-6, rtol=1e-4
        )


def test_every_reset_is_centre_warp_and_alpha_does_not_change_placement_rng():
    cfg = ReaderConfig(
        manifest="unused",
        weights="unused",
        sources=("a",),
        initial_read="centre_warp",
        questions=4,
        trajectory_chunk=2,
        trajectory_random_probability=1.0,
        trajectory_labels="unused",
        trajectory_sources=("a",),
        sensor=SensorConfig(pixels=2048, alpha=0.60),
    )
    frames = [torch.zeros(3, 32, 48, dtype=torch.uint8)] * 5
    clip = Clip(frames, [0.0, 0.6, 1.2, 1.8, 2.4], [0, 2, 4, 6, 8], [])
    gaze = {
        n: GazeLabel(0.5, 0.5, True) if i % 2 == 0 else GazeLabel(0.2, 0.8, True)
        for i, n in enumerate(clip.numbers)
    }
    low = training_layouts(
        clip, cfg, video=["v"], visit=0, gaze=gaze, strict_gaze=True, scheduled_alpha=0.43
    )[2]
    high = training_layouts(
        clip, cfg, video=["v"], visit=0, gaze=gaze, strict_gaze=True, scheduled_alpha=0.60
    )[2]
    assert all(row["fovea"] for row in low + high)
    assert {row["alpha"] for row in low} == {0.43}
    assert {row["alpha"] for row in high} == {0.60}
    assert [row["fixation"] for row in low] == [row["fixation"] for row in high]
    assert all(low[i]["fixation"] == [0.5, 0.5] for i in (0, 2, 4))
    assert low[1]["fixation"] != [0.5, 0.5]


def test_uniform_training_keeps_the_warp_schedule_and_reads_every_frame_whole(
    tiny_qwen, tmp_path, monkeypatch
):
    model, processor = tiny_qwen
    rows = [qa_entry("a", "1", 3), qa_entry("b", "0", 2)]
    frame = torch.randint(256, (2, 3, 64, 96), dtype=torch.uint8)
    clips = {
        tuple(e["video"]): Clip([frame, frame], [0.0, 0.3], [0, 9], e["records"]) for e in rows
    }
    manifest = dict(manifest_sha256="tiny-uniform-twin", fit=rows, splits={"fit": rows})
    monkeypatch.setattr(training, "load_acquisition_manifest", lambda *_: manifest)
    monkeypatch.setattr(training, "clock_contract", lambda *_, **__: {})
    monkeypatch.setattr(
        training, "load_training_clip", lambda entry, *_, **__: clips[tuple(entry["video"])]
    )
    monkeypatch.setattr(utils, "init_distributed", lambda *_, **__: (0, 1, torch.device("cpu")))
    monkeypatch.setattr(training, "load_qwen3", lambda *_: (deepcopy(model), processor))
    monkeypatch.setattr(training, "weights_identity", lambda *_: "tiny")
    monkeypatch.setattr(training, "WARP_FRAME", (32, 48))
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 0)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *_: torch.get_rng_state())
    layouts = []
    encode = training.FoveatedEncoder.encode_frames

    def recorded(encoder, frames, frame_layouts, *args, **kwargs):
        layouts.extend(frame_layouts)
        return encode(encoder, frames, frame_layouts, *args, **kwargs)

    monkeypatch.setattr(training.FoveatedEncoder, "encode_frames", recorded)

    def run(cfg, out):
        layouts.clear()
        training.train_reader(cfg, out)
        (log,) = out.glob("train_rank0_*.jsonl")
        draws = [
            (
                episode["position"],
                episode.get("video"),
                episode.get("padding", False),
                [(q["uid"], q["rotation"]) for q in episode["questions"]],
            )
            for line in log.read_text().splitlines()
            for episode in json.loads(line)["episodes"]
        ]
        return draws, list(layouts)

    cfg = ReaderConfig(
        manifest="unused",
        weights="unused",
        sources=("a", "b"),
        initial_read="centre_warp",
        batch_videos=2,
        questions=2,
        warmup_steps=0,
        gradient_checkpointing=False,
        sensor=SensorConfig(pixels=2048, alpha=0.60),
    )
    warp_draws, warp_layouts = run(cfg, tmp_path / "warp")
    uniform_draws, uniform_layouts = run(replace(cfg, train_uniform=True), tmp_path / "uniform")
    assert uniform_draws == warp_draws
    assert len(warp_draws) == 8 and sum(padding for _, _, padding, _ in warp_draws) == 2
    assert all(layout.fovea for layout in warp_layouts)
    assert uniform_layouts and not any(layout.fovea for layout in uniform_layouts)
    adapter = torch.load(tmp_path / "uniform" / "vision_lora_step0000004.pt", weights_only=True)
    assert adapter["meta"]["contract"]["train_uniform"] is True
    (log,) = (tmp_path / "uniform").glob("train_rank0_*.jsonl")
    episodes = [e for line in log.read_text().splitlines() for e in json.loads(line)["episodes"]]
    assert {e["read_policy"] for e in episodes if not e.get("padding")} == {"uniform"}


def qa_entry(source, video, count):
    """A training entry with `count` three-option questions."""
    return dict(
        video=[source, video],
        parent=f"{source}:{video}",
        source=source,
        records=[
            dict(
                question_uid=f"{source}:{video}:{i}",
                question_role="train",
                question="What is A?",
                options=["A. red", "B. blue", "C. green"],
                answer="A",
            )
            for i in range(count)
        ],
    )


def acquisition_plan(source: Clip) -> dict:
    """The stride-one reader clock that the native pairs of `source` are checked against."""
    rows = [dict(frame_index=n, pts=t) for n, t in zip(source.numbers, source.stamps)]
    return dict(
        config=dict(reader_stride=1, observation_dt=1.2),
        selected=rows,
        reader_indices=list(range(len(rows))),
    )


def training_run(monkeypatch, model, processor, clips: dict, sources):
    """The reader module with its loaders on `clips` (by source) and the tiny model."""
    entries = [
        dict(
            source=s,
            parent=f"{s}:fit",
            video=[s, "fit"],
            records=clips[s].records,
            plan=acquisition_plan(clips[s]),
        )
        for s in sources
    ]
    manifest = dict(manifest_sha256="tiny", fit=entries, splits={"fit": entries})
    monkeypatch.setattr(utils, "init_distributed", lambda *_, **__: (0, 1, torch.device("cpu")))
    monkeypatch.setattr(training, "load_qwen3", lambda *_: (model, processor))
    monkeypatch.setattr(training, "weights_identity", lambda *_: "tiny")
    monkeypatch.setattr(training, "load_acquisition_manifest", lambda *_: manifest)
    monkeypatch.setattr(training, "clock_contract", lambda *_, **__: {})
    monkeypatch.setattr(
        training, "load_acquisition_entry", lambda entry, **__: clips[entry["source"]]
    )
    monkeypatch.setattr(training, "WARP_FRAME", (120, 160))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 0)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *_: torch.get_rng_state())
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    return training


def object_clip():
    source = clip(3)
    source.records = [
        dict(
            question_uid="object:q0",
            question_role="train",
            question="Which object is larger?",
            options=["A. The red one.", "B. The blue one.", "C. They are the same size."],
            answer="B",
        ),
        dict(
            question_uid="object:q1",
            question_role="train",
            question="Which object is nearer?",
            options=["A. The red one.", "B. The blue one.", "C. Neither."],
            answer="A",
        ),
    ]
    return source


def natural_clip():
    source = clip(3)
    source.records = [
        dict(
            question_uid="nat:q0",
            question_role="train",
            question="What does this clip show?",
            options=["A. One scene.", "B. Another scene."],
            answer="A",
        ),
        dict(
            question_uid="nat:q1",
            question_role="train",
            question="Is the clip bright?",
            options=["A. Yes.", "B. No."],
            answer="B",
        ),
    ]
    return source


BASE = dict(
    manifest="unused.json",
    weights="unused",
    sources=("perception_test",),
    steps=2,
    batch_videos=1,
    questions=1,
    sensor=SENSOR,
    initial_read="centre_warp",
)


def test_a_run_with_a_vision_lora_keeps_steps_and_resumes_exactly(tiny_qwen, tmp_path, monkeypatch):
    model, processor = tiny_qwen
    copies = [copy.deepcopy(model) for _ in range(3)]
    clips = {"perception_test": object_clip(), "nextqa": natural_clip()}
    sources = ("perception_test", "nextqa")
    training = training_run(monkeypatch, copies[0], processor, clips, sources=sources)
    cfg = training.ReaderConfig(
        **dict(BASE, steps=4, batch_videos=2, save_every=1, sources=sources),
        vision_lora_rank=2,
        vision_lora_alpha=4,
        lr_vision=0.05,
        keep_steps=(1,),
    )
    training.train_reader(cfg, tmp_path / "straight")
    out = tmp_path / "straight"
    assert sorted(p.name for p in out.glob("vision_lora_step*.pt")) == [
        f"vision_lora_step000000{k}.pt" for k in (1, 2, 3, 4)
    ]
    final = torch.load(out / "vision_lora_step0000004.pt", weights_only=True)
    assert final["meta"]["contract"]["vision_lora"] == dict(rank=2, alpha=4)
    assert any(v.abs().sum() > 0 for k, v in final["state"].items() if "lora_B" in k)
    monkeypatch.setattr(training, "load_qwen3", lambda *_: (copies[1], processor))
    training.train_reader(cfg, tmp_path / "split", stop_after=2)
    monkeypatch.setattr(training, "load_qwen3", lambda *_: (copies[2], processor))
    training.train_reader(cfg, tmp_path / "split", resume=True)
    a = torch.load(out / "vision_lora_step0000004.pt", weights_only=True)["state"]
    b = torch.load(tmp_path / "split" / "vision_lora_step0000004.pt", weights_only=True)["state"]
    for k in a:
        assert torch.equal(a[k], b[k]), k
    with pytest.raises(ValueError, match="resume changed"):
        training.train_reader(replace(cfg, lr_vision=0.01), tmp_path / "split", resume=True)


def test_training_refuses_a_fovea_that_folds_before_anything_loads(tmp_path, monkeypatch):
    class LoadingError(Exception):
        pass

    def load():
        raise LoadingError

    monkeypatch.setattr(utils, "init_distributed", load)
    cfg = config(sources=("perception_test",), initial_read="centre_warp")
    with pytest.raises(LoadingError):
        training.train_reader(cfg, tmp_path / "run")
    monkeypatch.setattr(geometry, "_flow", lambda x, y, size_hw, density: (size_hw[1] - x, y))
    with pytest.raises(
        ValueError, match=r"at gaze \(0\.0, 0\.0\) on \(1080, 1920\): the warp folds"
    ):
        training.train_reader(cfg, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_a_run_without_sources_or_centre_warp_resets_is_refused_before_loading(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(utils, "init_distributed", lambda: pytest.fail("the run started"))
    with pytest.raises(ValueError, match="training sources"):
        training.train_reader(config(), tmp_path / "run")
    with pytest.raises(ValueError, match="centre-warp resets"):
        training.train_reader(config(sources=("perception_test",)), tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_reader_reads_the_derived_ledger(tmp_path):
    rows = [dict(frame_index=i, pts=0.3 * i) for i in range(4)]
    entry = dict(
        video=["a", "v"],
        source="a",
        parent="a:v",
        records=qa_entry("a", "v", 1)["records"],
        plan=dict(
            config=dict(reader_stride=1, observation_dt=0.3),
            selected=rows,
            reader_indices=list(range(4)),
        ),
    )
    contract = pair_contract(entry, 16)
    row = dict(
        video=entry["video"],
        trajectory_contract=contract,
        frames={"0": dict(g=1.0), "2": dict(x=0.2, y=0.7, g=0.0)},
    )
    derived = derive_row(row, entry)
    path = tmp_path / "placements.jsonl"
    path.write_text(json.dumps(derived) + "\n")
    cfg = ReaderConfig(
        manifest="unused",
        weights="unused",
        sources=("a",),
        initial_read="centre_warp",
        trajectory_sources=("a",),
        trajectory_labels=str(path),
    )
    labels = load_placements(cfg)
    assert all(label.fovea for label in labels[tuple(entry["video"])].values())
