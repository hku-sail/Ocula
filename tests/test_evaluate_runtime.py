"""Runtime selection and dispatch of the single evaluation entry (scripts/evaluate.py)."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from ocula.data.acquisition import Clip
from ocula.models import geometry
from ocula.models.compress import Compression
from ocula.models.geometry import SensorConfig
from ocula.runtime import flow as flow_runtime
from scripts import evaluate
from tests.fakes import cohort, pairs


def uniform_entry():
    settings = evaluate.ReadSettings(SensorConfig(pixels=8192, alpha=0.0), "uniform", 16)
    return (SimpleNamespace(), settings, lambda *a: ([], []), "uniform")


def control_entry(control="centre"):
    settings = evaluate.ReadSettings(SensorConfig(pixels=8192, alpha=0.43), "centre_warp", 16)
    return (
        SimpleNamespace(),
        settings,
        evaluate.Loop(None, 16, control=control, initial_read="centre_warp"),
        control,
    )


def learned_entry():
    settings = evaluate.ReadSettings(SensorConfig(pixels=8192, alpha=0.43), "centre_warp", 16)
    return (
        SimpleNamespace(),
        settings,
        evaluate.Loop(object(), 16, initial_read="centre_warp"),
        "ocula",
    )


@pytest.mark.parametrize(
    ("requested", "device", "encoders", "compiled_flow", "expected"),
    [
        ("auto", "cuda:0", {"ocula": learned_entry()}, False, "fast"),
        (
            "auto",
            "cuda:0",
            {"uniform#x2.pool2": uniform_entry(), "ocula": learned_entry()},
            False,
            "fast",
        ),
        ("auto", "cuda:0", {"uniform": uniform_entry()}, False, "reference"),
        (
            "auto",
            "cuda:0",
            {"centre": control_entry("centre"), "random": control_entry("seededrandom")},
            False,
            "reference",
        ),
        ("auto", "cuda:0", {"ocula": learned_entry()}, True, "reference"),
        ("auto", "cpu", {"ocula": learned_entry()}, False, "reference"),
        ("auto", "cpu", {"uniform": uniform_entry()}, False, "reference"),
        ("reference", "cuda:0", {"ocula": learned_entry()}, False, "reference"),
        ("reference", "cuda:0", {"ocula": learned_entry()}, True, "reference"),
        ("reference", "cpu", {"uniform": uniform_entry()}, False, "reference"),
        ("fast", "cuda:0", {"uniform": uniform_entry()}, False, "fast"),
        ("fast", "cuda:0", {"ocula": learned_entry()}, False, "fast"),
        (
            "fast",
            "cuda:0",
            {"uniform#x2": uniform_entry(), "ocula": learned_entry()},
            False,
            "fast",
        ),
    ],
)
def test_resolve_runtime_dispatch_table(requested, device, encoders, compiled_flow, expected):
    assert evaluate.resolve_runtime(requested, device, encoders, compiled_flow=compiled_flow) == (
        expected
    )


def test_resolve_runtime_rejects_fast_on_cpu_compiled_flow_and_unknown():
    with pytest.raises(ValueError, match="reference"):
        evaluate.resolve_runtime("fast", "cpu", {"ocula": learned_entry()})
    with pytest.raises(ValueError, match="--compiled-flow"):
        evaluate.resolve_runtime("fast", "cuda:0", {"ocula": learned_entry()}, compiled_flow=True)
    with pytest.raises(ValueError, match="unknown inference"):
        evaluate.resolve_runtime("typo", "cuda:0", {})


def test_unused_predictor_flag_resolves_auto_to_reference(monkeypatch):
    monkeypatch.setattr(evaluate, "FoveatedEncoder", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(
        evaluate, "load_predictor", lambda *a, **k: pytest.fail("unused predictor must not load")
    )
    reads = {"pair:4:8192": evaluate.parse_read("pair:4:8192")}
    encoders = evaluate.build_dup_reads(
        reads,
        SimpleNamespace(device="cuda:0"),
        None,
        "w",
        {},
        {"ocula": "unused.pt"},
        initial_read="centre_warp",
    )
    assert evaluate.resolve_runtime("auto", "cuda:0", encoders) == "reference"


def cli_argv(tmp_path, *extra):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(cohort()[0]) + "\n")
    out = tmp_path / "out"
    return (
        [
            "evaluate.py",
            "--weights",
            "unused",
            "--initial-read",
            "centre_warp",
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--reads",
            "pair:4:8192",
            *extra,
        ],
        out,
    )


def test_cli_defaults_and_help_expose_only_runtime_flag(tmp_path, monkeypatch, capsys):
    argv, _ = cli_argv(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    args = evaluate.parse_args()
    assert args.runtime == "auto" and not args.compiled_flow
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--help"])
    with pytest.raises(SystemExit) as error:
        evaluate.parse_args()
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "--runtime" in help_text and "--inference-runtime" not in help_text


def test_cli_rejects_fast_conflicts_and_cpu_before_loading_weights(tmp_path, monkeypatch, capsys):
    def no_load(*_args, **_kwargs):
        pytest.fail("invalid runtime request must fail before loading weights")

    monkeypatch.setattr(evaluate, "load_qwen3", no_load)

    argv, _ = cli_argv(tmp_path, "--runtime", "fast", "--compiled-flow")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        evaluate.main()
    assert error.value.code == 2 and "--runtime fast" in capsys.readouterr().err

    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID", "SLURM_NTASKS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    argv, out = cli_argv(tmp_path, "--runtime", "fast")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="reference"):
        evaluate.main()
    assert not out.exists()


def test_cli_runs_single_process_cpu_auto_as_reference(tmp_path, monkeypatch):
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID", "SLURM_NTASKS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    argv, out = cli_argv(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        evaluate,
        "load_qwen3",
        lambda *_: (SimpleNamespace(model=SimpleNamespace(visual=None)), None),
    )
    monkeypatch.setattr(evaluate, "weights_identity", lambda *_: "tiny")

    class Tower:
        def to(self, *_):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(evaluate, "FoveatedTower", lambda *_: Tower())
    monkeypatch.setattr(evaluate, "ReportingReader", lambda *_: None)
    monkeypatch.setattr(
        evaluate, "build_dup_reads", lambda *_, **__: {"pair:4:8192": uniform_entry()}
    )
    monkeypatch.setattr(evaluate, "memoize_geometry", lambda _: nullcontext(lambda: None))
    rows = [
        dict(
            uid=uid,
            bench="b",
            video="v",
            seconds=0.1,
            correct=1.0,
            logp=-0.1,
            visual_tokens=8,
            fovea_frames=0,
            meta=dict(category=cat),
        )
        for uid, cat in (("q0", "easy"), ("q1", "hard"))
    ]
    monkeypatch.setattr(evaluate, "score_video", lambda *_, **__: {"pair:4:8192": rows})
    evaluate.main()
    report = json.loads((out / "pair_4_8192.json").read_text())
    assert report["complete"]
    assert report["execution_runtime"] == {
        "requested": "auto",
        "name": "reference",
        "ranks": [{"name": "reference"}],
    }


def test_auto_with_compiled_flow_opens_optimized_flow_once_even_with_learned_policy(
    tmp_path, monkeypatch
):
    argv, out = cli_argv(tmp_path, "--compiled-flow")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(evaluate, "init_distributed", lambda *_, **__: (0, 1, torch.device("cuda")))
    monkeypatch.setattr(
        evaluate,
        "load_qwen3",
        lambda *_: (SimpleNamespace(model=SimpleNamespace(visual=None)), None),
    )
    monkeypatch.setattr(evaluate, "weights_identity", lambda *_: "tiny")

    class Tower:
        def to(self, *_):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(evaluate, "FoveatedTower", lambda *_: Tower())
    monkeypatch.setattr(evaluate, "ReportingReader", lambda *_: None)
    monkeypatch.setattr(
        evaluate, "build_dup_reads", lambda *_, **__: {"pair:4:8192": learned_entry()}
    )
    monkeypatch.setattr(evaluate, "memoize_geometry", lambda _: nullcontext(lambda: None))
    flow_entries = []
    original_flow = flow_runtime.optimized_flow

    def counting_flow(*args, **kwargs):
        flow_entries.append(1)
        return original_flow(*args, **kwargs)

    monkeypatch.setattr(flow_runtime, "optimized_flow", counting_flow)
    seen_patched = []

    def score(*_, **__):
        seen_patched.append(geometry._flow)
        return {
            "pair:4:8192": [
                dict(
                    uid=uid,
                    bench="b",
                    video="v",
                    seconds=0.1,
                    correct=1.0,
                    logp=-0.1,
                    visual_tokens=8,
                    fovea_frames=0,
                    meta=dict(category=cat),
                )
                for uid, cat in (("q0", "easy"), ("q1", "hard"))
            ]
        }

    monkeypatch.setattr(evaluate, "score_video", score)
    evaluate.main()
    report = json.loads((out / "pair_4_8192.json").read_text())
    assert flow_entries == [1] and len(seen_patched) == 1
    assert report["execution_runtime"]["requested"] == "auto"
    assert report["execution_runtime"]["name"] == "reference"
    assert report["execution_runtime"]["ranks"][0]["compiled_flow"]["calls"] == 0


def test_real_cpu_fast_context_matches_reference_for_all_group_a_reads(tiny_stack):
    """Real fast context (no graph stub, empty policy list) equals reference on every Group A read."""
    encoder, plain = tiny_stack
    records = [
        dict(
            question_uid="q-group-a",
            question="Which colour is the ball?",
            options=["A. red", "B. blue", "C. green", "D. yellow"],
            answer="B",
            task_type="mcq",
            meta={},
        )
    ]
    clip = Clip(pairs(3, 150, 260, seed=1), [0.0, 0.6, 1.2], [0, 9, 18], records)
    specs = (
        "pair:0.3s@256:16384",
        "pair:0.3s@256:16384#x2",
        "pair:0.3s@256:16384#x2.pool2",
        "pair:0.3s@256:16384#x2.medoid2",
        "pair:0.3s@256:16384#x2.rand25",
        "pair:0.3s@256:16384#x2.evs25",
        "pair:0.3s@256:16384#x2.divprune25",
    )
    settings = evaluate.ReadSettings(encoder.sensor, "centre_warp", 16)
    placements = evaluate.uniform_placements(encoder.sensor)
    reads = dict.fromkeys(specs, (encoder, settings, placements, "uniform"))
    reader = evaluate.ReportingReader(plain.model, plain.processor)

    def run(runtime_name):
        results = {}
        with (
            evaluate.inference_execution(runtime_name, reads) as execution,
            evaluate.memoize_geometry(execution.raster_plan),
        ):
            cache = {}
            for spec in specs:
                comp = evaluate.read_compression(spec)
                extra = (
                    {}
                    if comp is None
                    else dict(
                        compression=comp, encoded=(cache, ("0.3s@256", 16384, None, comp.factor))
                    )
                )
                results[spec] = evaluate.dup_scores(
                    reader,
                    execution.encoders[spec][0],
                    execution.encoders[spec][2],
                    clip,
                    ("b", "v"),
                    records,
                    **extra,
                )[0]
        return results, execution.metadata

    ref_rows, ref_meta = run("reference")
    fast_rows, fast_meta = run("fast")
    assert ref_meta == dict(name="reference")
    assert fast_meta["rank_stats"]["policies"] == 0
    assert fast_meta["rank_stats"]["predictor_graph"]["graph_captures"] == 0
    for spec in specs:
        assert fast_rows[spec]["prediction"] == ref_rows[spec]["prediction"]
        assert fast_rows[spec]["option_logp_exact"] == ref_rows[spec]["option_logp_exact"]
        assert fast_rows[spec]["visual_tokens"] == ref_rows[spec]["visual_tokens"]
        assert fast_rows[spec].get("compression") == ref_rows[spec].get("compression")
        if "#" in spec:
            assert fast_rows[spec]["compression"]["spec"] == str(
                Compression.parse(spec.split("#")[1])
            )
