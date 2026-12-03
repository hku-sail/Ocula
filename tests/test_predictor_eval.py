"""The Predictor's frozen DEV evaluation (ocula.training.predictor_eval) and its schedule in
training."""

import json
import random

import numpy as np
import pytest
import torch

from ocula.data.acquisition import Clip
from ocula.data.labels import GazeLabel
from ocula.data.pairs import pair_clip_drop_tail
from ocula.models.geometry import SensorConfig
from ocula.training import predictor as trainer
from ocula.training import predictor_eval as evaluation
from ocula.training.predictor_eval import PredictorDev
from ocula.utils import capture_rng, restore_rng
from tests.fakes import NUMBERS, STAMPS, frames, predictor, release, run


def entry(source, video, parent, media):
    return dict(
        source=source, video=[source, video], parent=parent, source_contract=dict(media=str(media))
    )


def config(**overrides):
    return trainer.PredictorConfig(
        manifest="fit",
        weights="weights",
        labels="labels",
        nominal_dt=0.6,
        episode_frames=16,
        **overrides,
    )


def dev_release(tmp_path, monkeypatch):
    manifest, labels = release(tmp_path)
    row = json.loads(labels.read_text())
    candidates = tmp_path / "candidates.jsonl"
    candidates.write_text(
        json.dumps(
            dict(
                video=row["video"],
                frames={
                    number: [[point["x"], point["y"], 5, 0]]
                    for number, point in row["frames"].items()
                },
            )
        )
        + "\n"
    )
    monkeypatch.setattr(evaluation, "load_acquisition_manifest", lambda _: manifest)
    return config(
        dev_manifest="dev-manifest",
        dev_labels=str(labels),
        dev_candidates=str(candidates),
        candidates="fit-candidates",
        candidate_objective="ranked_set",
        sft_routing_target="cell",
    )


def test_dev_loader_reads_the_frozen_roster_labels_and_candidates(tmp_path, monkeypatch):
    dev = evaluation.load_predictor_dev(dev_release(tmp_path, monkeypatch))
    (video,) = [tuple(e["video"]) for e in dev.entries]
    assert set(dev.labels) == set(dev.candidates) == {video}
    assert dev.identity == dict(version=evaluation.VERSION, manifest="m")


def test_no_dev_configuration_keeps_loader_inactive():
    assert evaluation.load_predictor_dev(config()) is None


def test_macro_weights_parents_then_sources_and_preserves_raw_episodes():
    entries = [
        entry("a", "v1", "p1", "1"),
        entry("a", "v2", "p1", "2"),
        entry("a", "v3", "p2", "3"),
        entry("b", "v4", "p3", "4"),
    ]
    rows = [
        dict(
            video=e["video"],
            source=e["source"],
            parent=e["parent"],
            window=[0, 2],
            metrics=dict(loss=value, forced=0),
        )
        for e, value in zip(entries, [0.0, 10.0, 20.0, 100.0], strict=True)
    ]
    report = evaluation.summarize_dev(rows, entries)
    assert report["by_source"]["a"]["metrics"]["loss"] == 12.5
    assert report["macro"]["loss"] == 56.25
    assert len(report["parents"]) == 3 and len(report["episodes"]) == 4
    for invalid in (rows[:-1], [rows[0], rows[0], *rows[2:]]):
        with pytest.raises(ValueError, match="roster"):
            evaluation.summarize_dev(invalid, entries)


def fixed_dev(count=2):
    entries = [entry("a", f"v{i}", f"p{i}", str(i)) for i in range(count)]
    labels = {tuple(e["video"]): {36: GazeLabel(0.7, 0.6)} for e in entries}
    candidates = {tuple(e["video"]): {36: [(0.7, 0.6, 5, 0), (0.2, 0.3, 4, 1)]} for e in entries}
    return PredictorDev(entries, labels, candidates, dict(files=dict(dev_manifest="frozen")))


def random_draws():
    return torch.rand(3), random.random(), np.random.rand(3)


@pytest.mark.parametrize("fail", [False, True])
def test_evaluation_is_autonomous_fixed_and_restores_rng_modes_and_gradients(monkeypatch, fail):
    model = predictor().train()
    model.predictor.token_norm.eval()
    modes = [module.training for module in model.modules()]
    parameter = next(model.parameters())
    parameter.grad = torch.ones_like(parameter)
    saved_grad = parameter.grad.clone()
    settings = config(
        hflip=1.0,
        candidates="c",
        candidate_objective="ranked_set",
        sft_routing_target="cell",
        pair_teacher_forcing=1.0,
    )
    dev = fixed_dev()
    source = Clip(frames(6), list(STAMPS), list(NUMBERS), [])
    clip = pair_clip_drop_tail(source)
    seen = []

    def visit(entry, labels, cfg, chance, *, episode_visit):
        assert cfg.episode_frames == 16 and cfg.window_sampling == "cycle"
        assert chance == 0 and episode_visit == 0
        random_draws()
        seen.append(entry["video"])
        return clip

    original = evaluation.pair_episode

    def episode(*args, **kwargs):
        assert kwargs["teacher_forcing"] == 0.0 and kwargs["rollout_mode"] == "greedy"
        assert not torch.is_grad_enabled() and all(
            not module.training for module in model.modules()
        )
        if fail:
            raise RuntimeError("test evaluation failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(trainer, "load_window", visit)
    monkeypatch.setattr(evaluation, "pair_episode", episode)
    state = capture_rng(torch.device("cpu"))
    expected = random_draws()
    restore_rng(state, torch.device("cpu"))
    if fail:
        with pytest.raises(RuntimeError, match="test evaluation failure"):
            evaluation.evaluate_predictor_dev(model, settings, dev, step=7, rank=0, world=1)
    else:
        report = evaluation.evaluate_predictor_dev(model, settings, dev, step=7, rank=0, world=1)
        assert report["macro"]["forced"] == 0 and report["protocol"]["hflip"] == 0
        assert seen == [e["video"] for e in dev.entries]
        repeated = evaluation.evaluate_predictor_dev(model, settings, dev, step=8, rank=0, world=1)
        assert repeated["episodes"] == report["episodes"]
    actual = random_draws()
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
    assert actual[1] == expected[1] and np.array_equal(actual[2], expected[2])
    assert [module.training for module in model.modules()] == modes
    assert torch.equal(parameter.grad, saved_grad)


def test_evaluation_shards_by_rank_and_checks_complete_gather(monkeypatch):
    dev = fixed_dev(5)
    clip = pair_clip_drop_tail(Clip(frames(6), list(STAMPS), list(NUMBERS), []))
    seen = []

    def visit(entry, *args, **kwargs):
        seen.append(entry["video"])
        return clip

    monkeypatch.setattr(trainer, "load_window", visit)
    monkeypatch.setattr(
        evaluation, "pair_episode", lambda *a, **k: (None, dict(loss=1.0, forced=0))
    )
    rows = [
        dict(
            video=e["video"],
            source=e["source"],
            parent=e["parent"],
            window=clip.numbers,
            metrics=dict(loss=1.0, forced=0),
        )
        for e in dev.entries
    ]

    def gather(local, world):
        assert world == 3 and [row["video"] for row in local] == [
            dev.entries[i]["video"] for i in (1, 4)
        ]
        return rows

    monkeypatch.setattr(evaluation, "gather", gather)
    result = evaluation.evaluate_predictor_dev(predictor(), config(), dev, step=0, rank=1, world=3)
    assert result["videos"] == 5 and seen == [dev.entries[i]["video"] for i in (1, 4)]


def test_training_eval_schedule_and_resume(tmp_path, monkeypatch):
    dev = fixed_dev(1)
    monkeypatch.setattr(trainer, "load_predictor_dev", lambda *a: dev)
    monkeypatch.setattr(
        trainer,
        "load_acquisition_window",
        lambda *a, **k: Clip(frames(6), list(STAMPS), list(NUMBERS), []),
    )
    evaluated = []

    def evaluate(*args, step, **kwargs):
        evaluated.append(step)
        return dict(step=step, macro=dict(loss=1.0))

    monkeypatch.setattr(trainer, "evaluate_predictor_dev", evaluate)
    out, _ = run(
        tmp_path,
        monkeypatch,
        steps=5,
        stop_after=3,
        dev_manifest="dev",
        dev_labels="labels-dev",
        dev_candidates="candidates-dev",
        eval_every=2,
        eval_at_start=True,
    )
    assert evaluated == [0, 2]
    saved = torch.load(out / "last.pt", weights_only=True)
    assert saved["last_eval_step"] == 2
    assert json.loads((out / "status.json").read_text())["last_eval_step"] == 2
    raw = json.loads((out / "config.json").read_text())["config"]
    settings = trainer.PredictorConfig(**dict(raw, sensor=SensorConfig(**raw["sensor"])))
    trainer.train_predictor(settings, out, resume=True)
    assert evaluated == [0, 2, 4, 5]
    assert json.loads((out / "status.json").read_text())["complete"]
    assert torch.load(out / "last.pt", weights_only=True)["last_eval_step"] == 5


def test_short_training_segment_does_not_run_final_dev(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "load_predictor_dev", lambda *a: fixed_dev(1))
    monkeypatch.setattr(
        trainer,
        "load_acquisition_window",
        lambda *a, **k: Clip(frames(6), list(STAMPS), list(NUMBERS), []),
    )
    monkeypatch.setattr(
        trainer, "evaluate_predictor_dev", lambda *a, **k: pytest.fail("unexpected DEV")
    )
    out, _ = run(
        tmp_path,
        monkeypatch,
        steps=5,
        stop_after=1,
        dev_manifest="dev",
        dev_labels="labels-dev",
        dev_candidates="candidates-dev",
    )
    status = json.loads((out / "status.json").read_text())
    assert not status["complete"] and status["last_eval_step"] == -1
