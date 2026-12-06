"""The cost profiler (scripts/profile_efficiency.py): a streaming pass charges every interval to one
stage and answers as the evaluator does, a compressed read selects each observation as the clip's
selection does, and the FLOP counter counts fused grouped-query attention."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from ocula.data.acquisition import Clip
from ocula.models.compress import Compression
from scripts import evaluate as eval_mod
from scripts import profile_efficiency as profiler
from tests.fakes import pairs

RECORDS = [
    dict(
        question_uid="q",
        question="Which colour is the ball?",
        options=["A. red", "B. blue", "C. green", "D. yellow"],
        answer="B",
        task_type="mcq",
        meta={},
    )
]
VIDEO = dict(bench="b", video_id="v", records=RECORDS)


class Marks(profiler.Clock):
    """A CPU clock that also lists its boundaries."""

    def __init__(self, counter=None):
        super().__init__(torch.device("cpu"), counter)

    def start(self):
        super().start()
        self.stages = []

    def mark(self, stage):
        self.stages.append(stage)
        super().mark(stage)


def clip():
    return Clip(pairs(3, 150, 260, seed=1), [0.0, 0.6, 1.2], [0, 9, 18], RECORDS)


def test_a_gaze_pass_charges_each_read_and_step_and_answers_like_the_evaluator(
    tiny_stack, tiny_predictor
):
    reader = profiler.TimedReader(tiny_stack[1].model, tiny_stack[1].processor)
    encoder = tiny_predictor.encoder
    loop = eval_mod.Loop(tiny_predictor, 16, tiny_predictor.prior)
    entry = (encoder, eval_mod.ReadSettings(encoder.sensor, "uniform", 16), loop, "gaze")
    clock = Marks()
    row = profiler.stream(reader, "gaze", entry, VIDEO, clip(), clock)
    assert clock.stages == ["control", "acquire"] * 3 + ["control", "answer", "answer"]
    plain = eval_mod.ReportingReader(reader.model, reader.processor)
    expected = eval_mod.loop_scores(
        plain, encoder, loop, clip(), RECORDS, encoder.sensor, ("b", "v")
    )
    assert row["option_logp_exact"] == expected[0]["option_logp_exact"]
    assert row["observations"] == 3 and row["encoded_tokens"] == expected[0]["visual_tokens"]
    with profiler.flop_counter() as counter:
        counted = Marks(counter)
        profiler.stream(reader, "gaze", entry, VIDEO, clip(), counted)
    assert sum(counted.totals.values()) == counter.get_total_flops()
    assert min(counted.totals[stage] for stage in ("acquire", "control", "answer")) > 0


@pytest.mark.parametrize(
    ("spec", "stages"),
    [
        ("x2", ["acquire"] * 3),
        ("x2.pool2", ["acquire", "select"] * 3),
        ("x2.evs25", ["acquire"] * 3 + ["clip_select"]),
    ],
)
def test_a_compressed_pass_selects_each_observation_as_the_clip_does(tiny_stack, spec, stages):
    encoder, plain = tiny_stack
    reader = profiler.TimedReader(plain.model, plain.processor)
    placements = eval_mod.uniform_placements(encoder.sensor)
    entry = (encoder, eval_mod.ReadSettings(encoder.sensor, "uniform", 16), placements, "uniform")
    clock = Marks()
    row = profiler.stream(reader, f"pair:0.6s@128:16384#{spec}", entry, VIDEO, clip(), clock)
    assert clock.stages == [*stages, "answer", "answer", "answer"]
    expected = eval_mod.dup_scores(
        eval_mod.ReportingReader(plain.model, plain.processor),
        encoder,
        placements,
        clip(),
        ("b", "v"),
        RECORDS,
        compression=Compression.parse(spec),
        encoded=({}, "key"),
    )[0]
    assert row["visual_tokens"] == expected["visual_tokens"]
    assert row["encoded_tokens"] == sum(expected["compression"]["encoded_tokens"])
    assert row["option_logp_exact"] == pytest.approx(expected["option_logp_exact"], abs=1e-5)


def test_a_random_control_reads_each_observation_at_the_evaluators_positions(tiny_stack):
    encoder, plain = tiny_stack
    reader = profiler.TimedReader(plain.model, plain.processor)
    loop = eval_mod.Loop(None, 2, control="seededrandom", seed=47, initial_read="centre_warp")
    entry = (encoder, eval_mod.ReadSettings(encoder.sensor, "centre_warp", 2), loop, "random")
    clock = Marks()
    row = profiler.stream(reader, "random", entry, VIDEO, clip(), clock)
    assert clock.stages == ["acquire"] * 3 + ["answer"] * 3
    expected = eval_mod.loop_scores(
        eval_mod.ReportingReader(plain.model, plain.processor),
        encoder,
        loop,
        clip(),
        RECORDS,
        encoder.sensor,
        ("b", "v"),
    )[0]
    assert row["visual_tokens"] == expected["visual_tokens"]
    assert row["option_logp_exact"] == pytest.approx(expected["option_logp_exact"], abs=1e-5)


def test_the_flop_counter_counts_a_fused_grouped_query_attention_as_its_matrix_products():
    query, key = torch.randn(1, 4, 6, 8), torch.randn(1, 2, 5, 8)
    with profiler.flop_counter() as fused:
        torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(query, key, key)
    with FlopCounterMode(display=False) as math:  # torch's own count of the two products
        torch.nn.functional.scaled_dot_product_attention(query, key, key, enable_gqa=True)
    assert fused.get_total_flops() == math.get_total_flops() > 0


def test_cli_path_overrides_update_only_selected_panel(tmp_path, monkeypatch):
    captured = {}

    def fake_profile(config, panel_name, args):
        captured["config"] = config
        captured["panel"] = panel_name
        captured["args"] = args

    monkeypatch.setattr(profiler, "profile", fake_profile)
    out = tmp_path / "out"
    profiler.main(
        [
            "--panel",
            "gaze",
            "--out",
            str(out),
            "--weights",
            "/local/qwen",
            "--manifests",
            str(tmp_path / "manifests"),
            "--vision-lora",
            str(tmp_path / "lora.pt"),
            "--predictor",
            f"ocula={tmp_path / 'pred.pt'}",
            "--predictor",
            "random=seededrandom:99",
            "--rounds",
            "1",
            "--warmup",
            "0",
        ]
    )
    cfg = captured["config"]
    assert captured["panel"] == "gaze"
    original = profiler.load_yaml(captured["args"].config)
    assert cfg["weights"] == original["weights"]
    assert cfg["manifests"] == original["manifests"]
    assert cfg["panels"]["frozen"] == original["panels"]["frozen"]
    assert cfg["panels"]["gaze"]["weights"] == "/local/qwen"
    assert cfg["panels"]["gaze"]["manifests"] == str(tmp_path / "manifests")
    assert cfg["panels"]["gaze"]["vision_lora"] == str(tmp_path / "lora.pt")
    assert cfg["panels"]["gaze"]["predictors"] == {
        "ocula": str(tmp_path / "pred.pt"),
        "random": "seededrandom:99",
    }
    assert "vision_lora" not in cfg["panels"]["frozen"]


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--predictor", "ocul_typo=other.pt"],
        ["--predictor", "missing_equals"],
        ["--predictor", "=no_name"],
        ["--predictor", "no_spec="],
        ["--predictor", "ocula=a.pt", "--predictor", "ocula=b.pt"],
    ],
)
def test_cli_rejects_malformed_or_duplicate_predictor_override(tmp_path, monkeypatch, bad_args):
    monkeypatch.setattr(profiler, "profile", lambda *_: pytest.fail("must reject before profiling"))
    with pytest.raises(SystemExit):
        profiler.main(["--panel", "gaze", "--out", str(tmp_path / "out"), *bad_args])


def test_single_question_profiles_after_warmup_with_panel_local_inputs(tmp_path, monkeypatch):
    config = profiler.load_yaml("configs/eval/efficiency.yaml")
    read = config["anchor"]
    cfg_path = tmp_path / "panels.json"
    cfg_path.write_text(json.dumps(config))
    out = tmp_path / "output"
    observed = []

    def load_sample(manifests, sample, per_set):
        assert manifests == tmp_path / "manifests" and sample == config["sample"]
        return [VIDEO]

    def load_panel(settings, panel, device):
        assert settings["weights"] == "other-base" and panel["vision_lora"] == "other-lora"
        sensor = SimpleNamespace(pixels=16384, alpha=0.43)
        entries = {read: (None, SimpleNamespace(sensor=sensor), None, "uniform")}
        return None, None, {read: eval_mod.parse_read(read)}, entries, {}

    def execution(runtime, entries):
        return nullcontext(SimpleNamespace(encoders=entries, raster_plan=None, metadata={}))

    def profile_question(run, names, index, rounds, device):
        observed.append(index)
        return {read: {}}

    monkeypatch.setattr(profiler, "load_sample", load_sample)
    monkeypatch.setattr(profiler, "load_panel", load_panel)
    monkeypatch.setattr(profiler, "profile_question", profile_question)
    monkeypatch.setattr(profiler, "gpu_state", lambda: "")
    monkeypatch.setattr(profiler, "environment", lambda model: {})
    monkeypatch.setattr(profiler, "read_clip", lambda *_: None)
    monkeypatch.setattr(profiler, "stream", lambda *_: None)
    monkeypatch.setattr(profiler, "Clock", lambda _: None)
    monkeypatch.setattr(eval_mod, "resolve_runtime", lambda *_: "reference")
    monkeypatch.setattr(eval_mod, "inference_execution", execution)
    monkeypatch.setattr(eval_mod, "memoize_geometry", lambda _: nullcontext(lambda: None))
    profiler.main(
        [
            "--config",
            str(cfg_path),
            "--panel",
            "gaze",
            "--out",
            str(out),
            "--manifests",
            str(tmp_path / "manifests"),
            "--weights",
            "other-base",
            "--vision-lora",
            "other-lora",
            "--warmup",
            "3",
        ]
    )
    report = json.loads(next(out.glob("*.json")).read_text())
    assert observed == [0] and len(report["records"]) == 1 and report["warmup"] == 1
    assert report["sample"] == dict(questions=1) and "code" not in report


def write_manifests(root, sets):
    """One manifest per set; each video holds the questions `{video}:{i}` with valid MCQ records."""
    root.mkdir()
    for name, videos in sets.items():
        rows = [
            dict(
                bench=name,
                video_id=video,
                media=f"/media/{video}.mp4",
                records=[
                    dict(
                        question_uid=f"{video}:{i}",
                        question="Which?",
                        options=["A. x", "B. y"],
                        answer="A",
                    )
                    for i in range(count)
                ],
            )
            for video, count in videos.items()
        ]
        (root / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return root


def test_load_sample_keeps_each_sampled_question_in_the_listed_order(tmp_path):
    manifests = write_manifests(tmp_path / "m", dict(s1=dict(a=2, b=1), s2=dict(c=3, d=1)))
    sample = dict(s2=["d:0", "c:2"], s1=["b:0", "a:1"])
    videos = profiler.load_sample(manifests, sample, None)
    assert [(v["video_id"], [r["question_uid"] for r in v["records"]]) for v in videos] == [
        ("d", ["d:0"]),
        ("c", ["c:2"]),
        ("b", ["b:0"]),
        ("a", ["a:1"]),
    ]
    assert [v["video_id"] for v in profiler.load_sample(manifests, sample, 1)] == ["d", "b"]
    with pytest.raises(SystemExit, match="s1: the manifest has no question a:7"):
        profiler.load_sample(manifests, dict(s1=["a:7"]), None)


def test_the_protocol_lists_twelve_distinct_core8_questions_per_dataset():
    config = profiler.load_yaml("configs/eval/efficiency.yaml")
    core8 = profiler.load_yaml("configs/eval/core8.yaml")["datasets"]
    sample = config["sample"]
    assert len(sample) == 8 and set(sample) <= set(core8)
    assert all(len(uids) == 12 for uids in sample.values())
    assert len({uid for uids in sample.values() for uid in uids}) == 96
