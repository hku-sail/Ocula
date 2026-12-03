"""The Reader's development reads (ocula.training.reader): checkpoint selection on fixed,
parent-isolated reads, and scoring a saved vision LoRA, which is checked against its base and
contract before any model loads and routed by the command line."""

import copy
import json
import signal
import sys
from dataclasses import replace

import pytest
import torch

from ocula import utils
from ocula.data.acquisition import Clip
from ocula.models.geometry import SensorConfig
from ocula.models.qwen3 import EmbeddedReader, FoveatedEncoder
from ocula.models.tower import FoveatedTower
from ocula.training import reader as training
from scripts import train_reader as cli


def config(**changes):
    return training.ReaderConfig(
        manifest="train.json",
        weights="tiny",
        sources=("pt",),
        sensor=SensorConfig(pixels=2048, alpha=0.26),
        initial_read="centre_warp",
        steps=2,
        batch_videos=1,
        questions=1,
        gradient_checkpointing=False,
        warmup_steps=0,
        **changes,
    )


PLAN = dict(  # the reader clock of clip(): one native pair
    config=dict(reader_stride=1, observation_dt=0.3),
    selected=[dict(frame_index=0, pts=0.0), dict(frame_index=9, pts=0.3)],
    reader_indices=[0, 1],
)


def entry(source, name, parent=None):
    return dict(
        video=[source, name],
        source=source,
        parent=parent or f"{source}:{name}",
        entry_sha256=name,
        plan=PLAN,
    )


def clip():
    generator = torch.Generator().manual_seed(16)
    return Clip(
        frames=[
            torch.randint(256, (3, 96, 160), dtype=torch.uint8, generator=generator)
            for _ in range(2)
        ],
        stamps=[0.0, 0.3],
        numbers=[0, 9],
        records=[
            dict(
                question_uid="size:q",
                question_role="train",
                question="Which object is larger?",
                options=["A. Red", "B. Blue"],
                answer="A",
            )
        ],
    )


def setup_run(monkeypatch, tiny_qwen):
    model, processor = tiny_qwen
    fit = dict(entry("pt", "fit"), records=clip().records)
    dev = entry("pt", "dev")
    manifest = dict(manifest_sha256="manifest-v1", fit=[fit], splits={"fit": [fit], "dev": [dev]})
    monkeypatch.setattr(training, "load_acquisition_manifest", lambda *_: manifest)
    monkeypatch.setattr(training, "clock_contract", lambda *_, **__: {})
    monkeypatch.setattr(training, "load_acquisition_entry", lambda *_, **__: clip())
    monkeypatch.setattr(utils, "init_distributed", lambda: (0, 1, torch.device("cpu")))
    monkeypatch.setattr(training, "load_qwen3", lambda *_: (model, processor))
    monkeypatch.setattr(training, "weights_identity", lambda *_: "tiny")
    monkeypatch.setattr(training, "WARP_FRAME", (120, 160))
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 0)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *_: torch.get_rng_state())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, *_: torch.set_rng_state(state))
    return model, processor, manifest


@pytest.mark.parametrize(
    "changes",
    [
        {"eval_reads": ({"name": "a"}, {"name": "a"})},
        {"eval_reads": ({"name": "a", "label_set": "labels"},)},
        {"eval_reads": ({"name": "a", "trajectory": True},)},
    ],
)
def test_development_configuration_refuses_ambiguous_reads(changes):
    with pytest.raises(ValueError):
        config(**changes)


@pytest.mark.parametrize("split", ["natsize", "motion_diagnostic", "fit", "test", "test_dev"])
@pytest.mark.parametrize("selection", [{"eval_every": 1}, {"eval_at_start": True}])
def test_checkpoint_selection_requires_named_development_splits(split, selection):
    with pytest.raises(ValueError):
        config(eval_split=split, **selection)


def test_evaluation_only_accepts_a_named_diagnostic_split(monkeypatch, tiny_qwen, tmp_path):
    split = "motion_diagnostic"
    _, _, manifest = setup_run(monkeypatch, tiny_qwen)
    manifest["splits"][split] = manifest["splits"].pop("dev")
    cfg = config(eval_split=split, eval_every=0, eval_at_start=False)
    out = tmp_path / split
    result = training.evaluate_reader(cfg, out)
    assert result["identity"]["config"]["eval_split"] == split
    assert (out / "summary.json").is_file()
    assert not (out / "best.json").exists()
    assert not (out / "best_vision_lora.pt").exists()


def test_development_reads_labels_and_requires_an_applicable_read(monkeypatch, tmp_path):
    dev = entry("pt", "dev")
    manifest = dict(manifest_sha256="dev-v1", splits={"dev": [dev]})
    monkeypatch.setattr(training, "check_warp", lambda *_: None)
    path = tmp_path / "gaze.jsonl"

    def write(x):
        path.write_text(json.dumps(dict(video=dev["video"], frames={"9": dict(x=x, y=0.5)})) + "\n")

    write(0.3)
    read = {"name": "label", "trajectory": True, "label_set": str(path), "sources": ["pt"]}
    cfg = config(eval_reads=(read,))
    first = training.load_reader_dev(cfg, manifest)
    assert first.labels["label"][tuple(dev["video"])][9].x == 0.3
    with pytest.raises(ValueError, match="absent source"):
        training.load_reader_dev(
            replace(cfg, eval_reads=({"name": "empty", "sources": ["missing"]},)), manifest
        )


def test_development_selection_is_macro_over_read_source_cells():
    def row(source, correct):
        return dict(source=source, correct=correct, ce=0.3)

    metrics = training.dev_metrics(
        {"label": [row("pt", True)], "centre": [row("pt", True)] * 3 + [row("natural", False)]}
    )
    assert metrics["macro_accuracy"] == pytest.approx(2 / 3)
    assert metrics["reads"]["centre"]["accuracy"] == 0.75


def test_fixed_development_reads_restore_modes_rng_and_skip_other_sources(monkeypatch, tiny_qwen):
    model, processor, manifest = setup_run(monkeypatch, tiny_qwen)
    natural = entry("natural", "dev")
    manifest["splits"]["dev"].append(natural)
    cfg = config(
        eval_every=1, eval_reads=({"name": "subset", "sources": ["pt"]}, {"name": "centre"})
    )
    plan = training.load_reader_dev(cfg, manifest)
    model.requires_grad_(False).train()
    tower = FoveatedTower(model.model.visual)
    tower.train()
    encoder = FoveatedEncoder(model, tower, cfg.sensor, weights_id="tiny")
    reader = EmbeddedReader(model, processor)
    before = torch.get_rng_state().clone()
    first = training.evaluate_reader_dev(cfg, plan, encoder, reader, rank=0, world=1, step=1)
    second = training.evaluate_reader_dev(cfg, plan, encoder, reader, rank=0, world=1, step=2)
    assert model.training and tower.training
    assert torch.equal(before, torch.get_rng_state())
    assert first["scores"] == second["scores"]
    assert {row["source"] for row in first["scores"]["subset"]} == {"pt"}
    assert {row["source"] for row in first["scores"]["centre"]} == {"pt", "natural"}


def test_development_reads_do_not_change_updates_and_resume_selection(
    monkeypatch, tiny_qwen, tmp_path
):
    model, processor, _ = setup_run(monkeypatch, tiny_qwen)
    copies = [copy.deepcopy(model) for _ in range(4)]
    cfg = config(eval_every=1)

    def adapter(run):
        return torch.load(tmp_path / run / "vision_lora_step0000002.pt", weights_only=True)["state"]

    monkeypatch.setattr(training, "load_qwen3", lambda *_: (copies[0], processor))
    training.train_reader(cfg, tmp_path / "straight")
    monkeypatch.setattr(training, "load_qwen3", lambda *_: (copies[1], processor))
    training.train_reader(replace(cfg, eval_every=0), tmp_path / "plain")
    a, b = adapter("straight"), adapter("plain")
    assert all(torch.equal(a[name], b[name]) for name in a)
    monkeypatch.setattr(training, "load_qwen3", lambda *_: (copies[2], processor))
    training.train_reader(cfg, tmp_path / "resumed", stop_after=1)
    monkeypatch.setattr(training, "load_qwen3", lambda *_: (copies[3], processor))
    training.train_reader(cfg, tmp_path / "resumed", resume=True)
    resumed = adapter("resumed")
    assert all(torch.equal(a[name], resumed[name]) for name in a)
    first_best = json.loads((tmp_path / "straight" / "best.json").read_text())
    resumed_best = json.loads((tmp_path / "resumed" / "best.json").read_text())
    assert first_best["step"] == resumed_best["step"]
    assert first_best["selection"] == resumed_best["selection"]
    assert len(list((tmp_path / "straight").glob("dev_step*.json"))) == 2


def test_evaluation_only_supports_the_base_reader(monkeypatch, tiny_qwen, tmp_path):
    setup_run(monkeypatch, tiny_qwen)
    out = tmp_path / "base_eval"
    result = training.evaluate_reader(config(), out)
    assert result["identity"]["checkpoint"]["vision_lora"] is None
    assert json.loads((out / "status.json").read_text())["complete"]
    assert result["metrics"]["reads"]["fovea"]["questions"] == 1


def test_initial_development_baseline_can_remain_best_and_resumes(monkeypatch, tiny_qwen, tmp_path):
    model, processor, _ = setup_run(monkeypatch, tiny_qwen)
    copies = [copy.deepcopy(model) for _ in range(2)]
    cfg = config(eval_at_start=True, eval_every=1)
    actual = training.evaluate_reader_dev

    def declining(*args, **kwargs):
        result = actual(*args, **kwargs)
        result["selection"]["value"] = 1.0 - kwargs["step"] / 10
        return result

    monkeypatch.setattr(training, "evaluate_reader_dev", declining)
    monkeypatch.setattr(training, "load_qwen3", lambda *_: (copies[0], processor))
    out = tmp_path / "baseline"
    training.train_reader(cfg, out, stop_after=1)
    initial = json.loads((out / "dev_step0000000.json").read_text())
    assert initial["step"] == 0
    selected = json.loads((out / "best.json").read_text())
    assert selected["step"] == 0
    best_path = out / "best_vision_lora.pt"
    assert best_path.read_bytes() == (out / selected["vision_lora_file"]).read_bytes()
    monkeypatch.setattr(training, "load_qwen3", lambda *_: (copies[1], processor))
    training.train_reader(cfg, out, resume=True)
    best = torch.load(best_path, weights_only=True)
    assert best["meta"]["step"] == 0
    assert all(torch.count_nonzero(v) == 0 for k, v in best["state"].items() if "lora_B" in k)
    assert len(list(out.glob("dev_step*.json"))) == 3
    selected = json.loads((out / "best.json").read_text())
    assert best_path.read_bytes() == (out / selected["vision_lora_file"]).read_bytes()


@pytest.fixture
def adapter(tmp_path):
    """The metadata layout train_reader writes, without allocating a model."""
    path = tmp_path / "vision_lora.pt"
    torch.save(
        dict(
            meta=dict(
                base_identity="tiny",
                contract=dict(vision_lora=dict(rank=2, alpha=4)),
                step=7,
                training_manifest="fit",
                rank=2,
                alpha=4,
            ),
            state={},
        ),
        path,
    )
    return path


def test_a_saved_adapter_and_the_base_pass(adapter):
    identity = training.evaluation_checkpoint("tiny", adapter)
    assert identity["step"] == 7 and identity["training_manifest"] == "fit"
    assert identity["vision_lora"]["path"] == str(adapter.resolve())
    assert training.evaluation_checkpoint("tiny", None)["vision_lora"] is None


def test_a_mismatched_adapter_is_rejected_before_the_model_loads(adapter, tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "init_distributed", lambda: (0, 1, torch.device("cpu")))
    monkeypatch.setattr(training, "weights_identity", lambda *_: "other-base")
    monkeypatch.setattr(training, "load_acquisition_manifest", lambda *_: {"fit": []})
    monkeypatch.setattr(training, "clock_contract", lambda *_, **__: {})
    monkeypatch.setattr(training, "load_reader_dev", lambda *_: object())
    monkeypatch.setattr(
        training, "load_qwen3", lambda *_: pytest.fail("the adapter was not checked first")
    )
    cfg = training.ReaderConfig(manifest="unused", weights="unused", sources=("a",))
    with pytest.raises(ValueError, match="base identity"):
        training.evaluate_reader(cfg, tmp_path / "eval", vision_lora_path=adapter)


def test_training_and_scoring_refuse_a_manifest_off_the_observation_clock(tmp_path, monkeypatch):
    def clock(manifest, expected):
        assert expected == "observation"
        raise ValueError("observation clock requires a retimed reader_stride=1 manifest")

    monkeypatch.setattr(utils, "init_distributed", lambda: (0, 1, torch.device("cpu")))
    monkeypatch.setattr(training, "load_acquisition_manifest", lambda *_: {"fit": []})
    monkeypatch.setattr(training, "clock_contract", clock)
    monkeypatch.setattr(training, "load_reader_dev", lambda *_: pytest.fail("clock first"))
    cfg = training.ReaderConfig(manifest="unused", weights="unused", sources=("a",))
    with pytest.raises(ValueError, match="observation clock"):
        training.open_reader_run(cfg, tmp_path / "run", 0, 1, torch.device("cpu"), resume=False)
    with pytest.raises(ValueError, match="observation clock"):
        training.evaluate_reader(cfg, tmp_path / "eval")


def test_the_command_line_routes_the_adapter_and_refuses_it_in_training(monkeypatch):
    received = {}
    monkeypatch.setattr(cli, "load_config", lambda *_: "config")
    monkeypatch.setattr(cli, "evaluate_reader", lambda *a, **k: received.update(args=a, kwargs=k))
    argv = ["train_reader", "--config", "c.yaml", "--out", "eval", "--eval-only"]
    monkeypatch.setattr(sys, "argv", [*argv, "--vision-lora", "v.pt"])
    cli.main()
    assert received["args"][0] == "config"
    assert str(received["kwargs"]["vision_lora_path"]) == "v.pt"
    monkeypatch.setattr(
        sys, "argv", ["train_reader", "--config", "c.yaml", "--out", "run", "--vision-lora", "v.pt"]
    )
    with pytest.raises(SystemExit):
        cli.main()
