"""The MCQ evaluator (scripts/evaluate.py): read specs, shared decoding, the shared loop
and its predictors, controls on the actual renderer layouts, compressed reads, option outputs, the
inference runtimes and the command line's failure reports."""

import copy
import json
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ocula.runtime.fast as fast
from ocula.data.acquisition import Clip
from ocula.data.eval_protocol import parse_frames
from ocula.data.labels import GazeLabel
from ocula.data.mcq import answer_token_ids
from ocula.data.source_clock import MissingFrameError
from ocula.models import geometry
from ocula.models.compress import Compression
from ocula.models.geometry import Layout, SampledLayout, SensorConfig, render, sensor_layout
from ocula.models.lora import (
    add_vision_lora,
    load_vision_lora,
    save_vision_lora,
    vision_lora_named_parameters,
)
from ocula.models.predictor import GazePredictor, GazePredictorConfig
from ocula.models.qwen3 import NATIVE_PAIR, EmbeddedReader, FoveatedEncoder
from ocula.models.tower import FoveatedTower
from ocula.rollout import AcquisitionLoop
from ocula.runtime.sensor import raster_plan
from ocula.training import predictor as trainer
from ocula.training.predictor import CHECKPOINT_KIND
from ocula.utils import file_hash
from scripts import evaluate as eval_mod
from scripts.evaluate import (
    inference_execution,
    memoize_geometry,
    parse_read,
    read_name,
    replay_placements,
)
from tests.fakes import cohort, evaluator_reads, frames, pairs


def test_parse_read():
    assert parse_read("pair:0.3s@256:16384|replay:0.26") == ("0.3s@256", 16384, "replay:0.26", None)
    assert parse_read("pair:128:32768:s480|gz:0.26") == ("128", 32768, "gz:0.26", 480)
    assert parse_read("pair:0.3s@256:16384")[2] == "uniform"
    for bad in (
        "uniform:128:262144",
        "pair:1:32768",
        "pair:0.3@256:32768",
        "pair:128:32768:480",
        "pair:128:32768:s16",
        "pair:128:32768:s480:s240",
    ):
        with pytest.raises(ValueError):
            parse_read(bad)
    assert parse_frames("0.6s@128") == (128, 0.6)
    assert read_name("pair:128:32768:s480|gz:0.26") == "pair_128_32768_s480__gz_0.26"


def test_reads_share_one_decode_per_frame_and_one_shrink_per_side_and_frame(monkeypatch):
    class Image:
        def __init__(self, index):
            self.index = index

        def convert(self, mode):
            return np.full((720, 1280, 3), self.index, np.uint8)

    decoded, shrunk = [], []

    def decode(media, frames):
        decoded.extend(f["frame_index"] for f in frames)
        return {f["frame_index"]: Image(f["frame_index"]) for f in frames}

    original = eval_mod.shrink_short_side

    def shrink(frame, side):
        shrunk.append((side, int(frame[0, 0, 0])))
        return original(frame, side)

    clips = []

    def pair(*args):
        clips.append(args[2])
        return original_pair(*args)

    original_pair = eval_mod.pair_clip
    monkeypatch.setattr(eval_mod, "decode_grouped", decode)
    monkeypatch.setattr(eval_mod, "shrink_short_side", shrink)
    monkeypatch.setattr(eval_mod, "pair_clip", pair)
    monkeypatch.setattr(
        eval_mod, "dup_scores", lambda *_: [dict(uid="q", correct=1.0, logp=-0.1, visual_tokens=8)]
    )
    names = ("pair:4:16384:s360", "pair:4:32768:s360", "pair:4:16384")
    reads = {r: parse_read(r) for r in names}
    settings = eval_mod.ReadSettings(None, "uniform", 16)
    encoders = dict.fromkeys(names, (SimpleNamespace(), settings, None, "uniform"))
    video = dict(bench="b", video_id="v", records=[dict(question_uid="q", meta={})])
    pts = [k / 10 for k in range(10)]
    out = eval_mod.score_frames(video, reads, "media", pts, list(range(10)), None, encoders)
    assert len(decoded) == len(set(decoded)) == 4  # each sampled frame decoded once for every read
    assert len(shrunk) == len(set(shrunk)) == 8  # once per (side, frame)
    assert len(clips) == 2  # native pairs once per (FRAMES, side)
    assert out["pair:4:16384:s360"][0]["source_size"] == [360, 640]
    assert out["pair:4:32768:s360"][0]["source_size"] == [360, 640]
    assert out["pair:4:16384"][0]["source_size"] == [720, 1280]
    assert out["pair:4:16384"][0]["read_protocol"]["control"] == "uniform"


def test_a_missing_frame_rescores_on_the_decoded_frames_and_rows_record_the_cut(monkeypatch):
    cut = dict(stop_exclusive=3)
    monkeypatch.setattr(eval_mod, "local_media", lambda media, media_root=None: nullcontext(media))
    legal = ([0.0, 0.1, 0.2], [0, 1, 2], cut)
    monkeypatch.setattr(eval_mod, "legal_frames", lambda media, video: legal)
    monkeypatch.setattr(eval_mod, "decoded_frames", lambda media, pts, legal, c: legal[:2])
    calls = []

    def scores(_video, _reads, _media, _pts, legal, *_):
        calls.append(list(legal))
        if len(calls) == 1:
            raise MissingFrameError("missing frame_index fixture")
        return {"r": [{"sampling": {}}]}

    monkeypatch.setattr(eval_mod, "score_frames", scores)
    result = eval_mod.score_video(dict(media="v"), {}, None, {})
    assert calls == [[0, 1, 2], [0, 1]]
    assert result["r"][0]["sampling"]["frame_cut"] is cut


def test_memoized_geometry_plans_with_the_given_planner():
    sensor = SensorConfig(pixels=8192, alpha=0.26, radius=0.1)
    frame = torch.randint(
        0, 256, (3, 180, 320), dtype=torch.uint8, generator=torch.Generator().manual_seed(1)
    )
    gazes = [(0.5, 0.5), (0.2, 0.8), (0.5, 0.5)]
    before = [render(frame, sensor_layout((180, 320), g, True, sensor)) for g in gazes]
    plans = []

    def planner(layout, device):
        plans.append(layout)
        return raster_plan(layout, device)

    originals = geometry.radial_layout, geometry.general_raster
    with memoize_geometry(planner) as forget:
        after = [render(frame, sensor_layout((180, 320), g, True, sensor)) for g in gazes]
        forget()
    assert (geometry.radial_layout, geometry.general_raster) == originals
    assert all(torch.equal(x, y) for x, y in zip(before, after, strict=True))
    assert len(plans) == 2  # one plan per memoized warp
    with pytest.raises(RuntimeError, match="inside"), memoize_geometry(planner):
        raise RuntimeError("inside")
    assert (geometry.radial_layout, geometry.general_raster) == originals


def test_shared_loop_reads_the_predictors_own_episodes_and_resets_both_sides(monkeypatch):
    class Obs:
        def __init__(self, fovea):
            self.tokens, self.fovea = 8, fovea
            self.layout = type("EncodedGrid", (), dict(grid=(2, 4)))()

    calls = []

    class Predictor:
        def rollout(self, frames, stamps, mode):
            calls.append((list(stamps), mode))
            return type("Path", (), dict(observations=[Obs(i > 0) for i in range(len(frames))]))

    encoded = []

    class Encoder:
        def encode_frames(self, frames, layouts, fixations, taps):
            encoded.append([(lay.gaze, lay.fovea) for lay in layouts])
            return [Obs(lay.fovea) for lay in layouts]

    class Layout:
        def __init__(self, gaze, fovea):
            self.gaze, self.fovea = tuple(gaze), fovea

    monkeypatch.setattr(
        eval_mod, "sensor_layout", lambda size, gaze, fovea, sensor: Layout(gaze, fovea)
    )
    seen = []
    monkeypatch.setattr(
        eval_mod,
        "score_questions",
        lambda reader, obs, stamps, records, plan: seen.append(obs) or [dict(uid="q")],
    )
    frames = [torch.zeros(3, 4, 4, dtype=torch.uint8) for _ in range(65)]
    clip = Clip(frames, [0.3 * k for k in range(65)], list(range(65)), [dict(question_uid="q")])
    (row,) = eval_mod.loop_scores(None, Encoder(), eval_mod.Loop(Predictor(), 32), clip, [{}], None)
    assert [len(stamps) for stamps, _ in calls] == [32, 32] and calls[0][1] == "greedy"
    assert encoded == [[((0.5, 0.5), False)]]  # a lone last frame starts an episode: read whole
    assert len(seen[0]) == 65 and row["visual_tokens"] == 65 * 8 and row["fovea_frames"] == 62
    encoded.clear()
    (row,) = eval_mod.loop_scores(None, Encoder(), eval_mod.Loop(None, 32), clip, [{}], None)
    assert [len(e) for e in encoded] == [32, 32, 1]
    assert all(e[0] == ((0.5, 0.5), False) and all(f for _, f in e[1:]) for e in encoded)
    assert row["fovea_frames"] == 62


def test_a_shared_read_refuses_a_predictor_trained_at_another_sensor(monkeypatch):
    predictor = SimpleNamespace(encoder=SimpleNamespace(sensor=SensorConfig(pixels=8192)))
    monkeypatch.setattr(trainer, "loop_from_checkpoint", lambda *a, **k: (predictor, {}))
    with pytest.raises(ValueError, match="predictor's sensor"):
        eval_mod.load_predictor("k.pt", SensorConfig(pixels=16384), None, None, "cpu")
    with pytest.raises(ValueError, match="only changes alpha"):
        eval_mod.load_predictor(
            "k.pt", SensorConfig(pixels=16384), None, None, "cpu", allow_sensor_transfer=True
        )


def test_a_predictor_reads_pairs_on_its_trained_clock(monkeypatch):
    class Predictor:
        nominal_dt, prior = 0.6, (0.5, 0.5)
        initial_read, decode_mode, sensor_transfer = "uniform", "greedy", None
        encoder = SimpleNamespace()

    monkeypatch.setattr(eval_mod, "load_predictor", lambda *a, **kwargs: Predictor())
    model = type("Model", (), dict(device="cpu"))()
    good = "pair:0.3s@64:16384|s:0.26"
    built = eval_mod.build_dup_reads(
        {good: parse_read(good)}, model, None, {}, {"s": "k.pt"}, initial_read="uniform"
    )
    assert isinstance(built[good][2], eval_mod.Loop) and built[good][2].chunk == 16
    bad = "pair:0.6s@64:16384|s:0.26"
    with pytest.raises(ValueError, match="observation clock"):
        eval_mod.build_dup_reads(
            {bad: parse_read(bad)}, model, None, {}, {"s": "k.pt"}, initial_read="uniform"
        )


def test_loaded_predictor_is_rebuilt_from_its_contract_and_frozen(tiny_stack, tmp_path):
    encoder, _reader = tiny_stack
    model = GazePredictor(
        GazePredictorConfig(
            feature_dim=64, dim=16, heads=2, frequencies=2, memory_slots=2, visit_grid=4
        )
    )
    trained = AcquisitionLoop(model, encoder, nominal_dt=0.3, decode_mode="ranked_ior", ior_dwell=2)
    path = tmp_path / "predictor.pt"
    torch.save(
        dict(kind=CHECKPOINT_KIND, contract=trained.contract(), state_dict=model.state_dict()),
        path,
    )
    loop = eval_mod.load_predictor(str(path), encoder.sensor, encoder.model, encoder.tower, "cpu")
    assert loop.contract() == trained.contract() and loop.decode_mode == "ranked_ior"
    loaded = loop.predictor.state_dict()
    assert all(torch.equal(loaded[k], v) for k, v in model.state_dict().items())
    assert not loop.training
    assert all(not parameter.requires_grad for parameter in loop.predictor.parameters())
    encoder.model._ocula_vision_lora_id = "another adapter"
    with pytest.raises(
        ValueError, match=r"another contract \(differs in: encoder\.vision_lora_id\)"
    ):
        eval_mod.load_predictor(str(path), encoder.sensor, encoder.model, encoder.tower, "cpu")


@pytest.mark.parametrize("runtime_name", ["reference", "fast"])
def test_runtime_scope_preserves_uniform_and_gaze_outputs(
    tiny_stack, tiny_predictor, runtime_name, cpu_graphs
):
    # Exercise real sensor/predictor/vision composition on tiny CPU Qwen; the
    # eager graph stand-in cannot establish actual CUDA-graph or 8B GPU parity.
    reader = tiny_stack[1]
    reads = evaluator_reads(tiny_predictor)
    loop = reads["gaze"][2]
    baseline = reads["uniform"][0]
    frames = [torch.full((2, 3, 64, 96), value, dtype=torch.uint8) for value in (20, 120)]
    stamps = [0.0, 0.3]
    answers = answer_token_ids(reader.tokenizer, ("A", "B"))
    with torch.no_grad():
        reference = loop.policy.rollout(frames, stamps, mode="greedy")
        logits_before = reader.option_logits(reference.observations, stamps, "Color?", answers)
        uniform_before = baseline.encode(frames[0], torch.tensor([0.5, 0.5]), False)
    with inference_execution(runtime_name, reads) as execution:
        metadata, run = execution.metadata, execution.encoders["gaze"][2]
        assert not torch.is_grad_enabled()
        assert execution.encoders["uniform"] == reads["uniform"]
        if runtime_name == "fast":
            assert run.policy is not loop.policy and replace(run, policy=loop.policy) == loop
            assert metadata["applied_reads"] == ["gaze", "uniform"]
        else:
            assert execution.encoders is reads and execution.raster_plan is eval_mod.raster_plan
        actual = run.policy.rollout(frames, stamps, mode="greedy")
        logits_after = reader.option_logits(actual.observations, stamps, "Color?", answers)
        uniform_after = baseline.encode(frames[0], torch.tensor([0.5, 0.5]), False)
    torch.testing.assert_close(logits_before, logits_after, rtol=0, atol=0)
    torch.testing.assert_close(uniform_before.features, uniform_after.features, rtol=0, atol=0)
    torch.testing.assert_close(uniform_before.embeds, uniform_after.embeds, rtol=0, atol=0)
    if runtime_name != "reference":
        assert metadata["rank_stats"]["policies"] == 1
    else:
        assert metadata == dict(name="reference")


def test_unknown_runtime_names_fail():
    with pytest.raises(ValueError, match="unknown inference"), inference_execution("typo", {}):
        pass


def test_fast_execution_of_a_baseline_only_panel_takes_the_runtime_planner(monkeypatch):
    reads = {"uniform": (object(), None, None, "uniform")}
    calls = []
    runtime = SimpleNamespace(
        identity=dict, stats={"complete": True}, sensor=SimpleNamespace(raster_plan=object())
    )

    @contextmanager
    def dispatch(policies):
        calls.append(policies)
        yield runtime

    monkeypatch.setattr(fast, "fast_runtime", dispatch)
    with eval_mod.inference_execution("fast", reads) as execution:
        assert execution.metadata["applied_reads"] == ["uniform"]
        assert execution.raster_plan is runtime.sensor.raster_plan
        assert execution.encoders == reads
    assert calls == [[]]
    assert execution.metadata["rank_stats"] == {"complete": True}


def test_adapted_predictor_loading_binds_reader_and_explicit_alpha_transfer(tiny_qwen, tmp_path):
    model, _ = tiny_qwen
    clean = copy.deepcopy(model)
    config = trainer.PredictorConfig(
        manifest="unused",
        weights="unused",
        sensor=SensorConfig(alpha=0.43, pixels=4096),
        nominal_dt=0.6,
        episode_frames=16,
        initial_read="centre_warp",
        rollout_mode="ranked_ior",
        predictor_dim=16,
        predictor_heads=2,
        tap_blocks=(2, 1),
    )
    add_vision_lora(model, 2, 4)
    with torch.no_grad():
        for name, parameter in vision_lora_named_parameters(model):
            if "lora_B" in name:
                parameter.fill_(0.005)
    adapter = tmp_path / "adapter.pt"
    save_vision_lora(model, adapter, dict(rank=2, alpha=4, base_identity="tiny"))
    model._ocula_vision_lora_id = file_hash(adapter)
    tower = FoveatedTower(model.model.visual)
    encoder = FoveatedEncoder(
        model,
        tower,
        config.sensor,
        weights_id="tiny",
        tap_blocks=(2, 1),
    )
    trained = AcquisitionLoop(
        GazePredictor(config.predictor_config(model.config.vision_config.hidden_size)),
        encoder,
        nominal_dt=0.6,
        initial_read="centre_warp",
        decode_mode="ranked_ior",
    )
    checkpoint = tmp_path / "predictor.pt"
    torch.save(
        dict(
            kind=trainer.CHECKPOINT_KIND,
            contract=trained.contract(),
            state_dict=trained.predictor.state_dict(),
        ),
        checkpoint,
    )
    model = clean
    meta = load_vision_lora(model, adapter, merge=True)
    assert meta["base_identity"] == "tiny"
    tower = FoveatedTower(model.model.visual)
    spec = str(checkpoint)
    target = replace(config.sensor, alpha=0.60)
    transferred = eval_mod.load_predictor(
        spec, target, model, tower, "cpu", allow_sensor_transfer=True
    )
    assert transferred.encoder.sensor.alpha == 0.60 and encoder.sensor.alpha == 0.43
    assert transferred.initial_read == "centre_warp"
    assert transferred.decode_mode == "ranked_ior"
    assert transferred.sensor_transfer["trained_sensor"]["alpha"] == 0.43
    loop = eval_mod.Loop(
        transferred,
        16,
        initial_read="centre_warp",
        decode_mode="ranked_ior",
        sensor_transfer=transferred.sensor_transfer,
    )
    receipt = eval_mod.read_protocol_receipt(loop, target)
    assert receipt["sensor_transfer"]["evaluated_sensor"]["alpha"] == 0.60
    frame = torch.stack(frames(2))
    full = transferred.encoder.encode(frame, torch.tensor([0.5, 0.5]), True)
    prefix = copy.copy(transferred.encoder)
    prefix.reader_outputs = False
    tapped = prefix.encode(frame, torch.tensor([0.5, 0.5]), True)
    assert torch.equal(full.deep, tapped.deep) and torch.equal(full.features, tapped.features)
    for parameter in transferred.predictor.parameters():
        assert not parameter.requires_grad


def test_label_replay_requires_complete_centre_reset_ledger():
    clip = Clip(frames(3), [0.0, 0.6, 1.2], [0, 2, 4], [])
    labels = {("s", "v"): {0: GazeLabel(0.5, 0.5), 2: GazeLabel(0.2, 0.3), 4: GazeLabel(0.5, 0.5)}}
    place = replay_placements(
        labels, SensorConfig(alpha=0.6), initial_read="centre_warp", episode_frames=2
    )
    layouts, _ = place(clip, dict(video=["s", "v"]))
    assert all(layout.fovea for layout in layouts)
    del labels[("s", "v")][2]
    with pytest.raises(ValueError, match="every observation"):
        place(clip, dict(video=["s", "v"]))


class RecordingEncoder:
    def __init__(self, *args, **kwargs):
        self.calls = []

    def encode_frames(self, frames, layouts, fixations, taps):
        assert not taps
        self.calls.append((list(frames), list(layouts), list(fixations)))
        return [
            SimpleNamespace(tokens=layout.tokens, fovea=layout.fovea, layout=layout)
            for layout in layouts
        ]


def fixture_clip(count=7):
    return Clip(
        [torch.zeros(3, 48, 64, dtype=torch.uint8) for _ in range(count)],
        [0.3 * index for index in range(count)],
        [index * 9 for index in range(count)],
        [dict(question_uid="q")],
    )


@pytest.fixture
def score_stub(monkeypatch):
    monkeypatch.setattr(eval_mod, "score_questions", lambda *args: [dict(uid="q")])


@pytest.mark.usefixtures("score_stub")
def test_alpha0_uses_radial_renderer_after_each_uniform_first_frame():
    sensor = SensorConfig(pixels=4096, alpha=0)
    clip, encoder = fixture_clip(), RecordingEncoder()
    loop = eval_mod.Loop(None, 3, (0.2, 0.7), "warp-alpha0")
    (result,) = eval_mod.loop_scores(None, encoder, loop, clip, clip.records, sensor, ("b", "v"))
    assert [len(call[0]) for call in encoder.calls] == [3, 3, 1]
    for _, layouts, fixations in encoder.calls:
        assert type(layouts[0]) is Layout and not layouts[0].fovea
        assert layouts[0].gaze == (0.2, 0.7)
        assert torch.allclose(fixations[0], torch.tensor([0.2, 0.7]))
        assert all(type(layout) is SampledLayout and layout.fovea for layout in layouts[1:])
        assert all(layout.grid == layouts[0].grid for layout in layouts)
    assert result["fovea_frames"] == 4


def recorded_gazes(loop, clip=None, key=("benchmark", "source")):
    clip = clip or fixture_clip()
    encoder = RecordingEncoder()
    eval_mod.loop_scores(
        None, encoder, loop, clip, clip.records, SensorConfig(pixels=4096, alpha=0), key
    )
    return [[tuple(layout.gaze) for layout in layouts] for _, layouts, _ in encoder.calls]


@pytest.mark.usefixtures("score_stub")
def test_random_is_pure_seeded_and_source_specific_without_global_rng():
    loop = eval_mod.Loop(None, 3, (0.2, 0.7), "seededrandom", 47)
    first = recorded_gazes(loop)
    np.random.seed(912)
    torch.manual_seed(23)
    assert recorded_gazes(loop) == first
    assert recorded_gazes(replace(loop, seed=48)) != first
    assert recorded_gazes(loop, key=("benchmark", "other-source")) != first
    assert all(episode[0] == loop.prior for episode in first)
    later = [gaze for episode in first for gaze in episode[1:]]
    assert len(set(later)) == 4
    assert all(0 <= x < 1 and 0 <= y < 1 and (x, y) != (0.5, 0.5) for x, y in later)


@pytest.mark.usefixtures("score_stub")
def test_random_positions_do_not_depend_on_questions_or_future_clip_tail():
    loop = eval_mod.Loop(None, 3, control="seededrandom", seed=47)
    clip = fixture_clip()
    original = recorded_gazes(loop, clip)
    clip.records = [dict(question_uid="different", question="unseen", answer="D")]
    assert recorded_gazes(loop, clip) == original
    shorter = fixture_clip(5)
    observed = recorded_gazes(loop, shorter)
    assert observed[0] == original[0] and observed[1] == original[1][:2]


@pytest.mark.usefixtures("score_stub")
def test_centre_does_not_consult_training_probability():
    loop = eval_mod.Loop(None, 3)
    assert recorded_gazes(loop) == [[(0.5, 0.5)] * 3, [(0.5, 0.5)] * 3, [(0.5, 0.5)]]


def test_explicit_control_targets_and_validation():
    assert eval_mod.control_target("centre") == ("centre", None)
    assert eval_mod.control_target("warp-alpha0") == ("warp-alpha0", None)
    assert eval_mod.control_target("seededrandom:47") == ("seededrandom", 47)
    assert eval_mod.control_target("checkpoint.pt") is None
    for target in ("seededrandom", "seededrandom:", "seededrandom:abc", "seededrandomBAD:4"):
        with pytest.raises(ValueError, match="seededrandom:INTEGER"):
            eval_mod.control_target(target)


def test_build_controls_follow_the_initial_read_and_enforce_alpha0(monkeypatch):
    monkeypatch.setattr(eval_mod, "FoveatedEncoder", RecordingEncoder)
    reads = {
        name: eval_mod.parse_read(f"pair:0.3s@8:4096|{name}:{alpha}")
        for name, alpha in (("zero", 0), ("centre", 0.1), ("random", 0.1))
    }
    controls = dict(zero="warp-alpha0", centre="centre", random="seededrandom:9")
    for initial_read in ("uniform", "centre_warp"):
        built = eval_mod.build_dup_reads(
            reads, None, None, {}, controls, initial_read=initial_read, episode_frames=3
        )
        assert built["zero"][2].control == "warp-alpha0"
        assert built["random"][2].seed == 9
        assert all(parts[2].initial_read == initial_read for parts in built.values())
        assert all(parts[2].chunk == 3 and parts[2].prior == (0.5, 0.5) for parts in built.values())
        assert built["random"][1] == eval_mod.ReadSettings(
            SensorConfig(pixels=4096, alpha=0.1), initial_read, 3
        )
    invalid = {"zero": eval_mod.parse_read("pair:0.3s@8:4096|zero:0.1")}
    with pytest.raises(ValueError, match="explicit :0"):
        eval_mod.build_dup_reads(
            invalid, None, None, {}, dict(zero="warp-alpha0"), initial_read="uniform"
        )


def test_replays_follow_the_initial_read(monkeypatch):
    monkeypatch.setattr(eval_mod, "FoveatedEncoder", RecordingEncoder)
    clip = fixture_clip(4)
    centre, point = GazeLabel(0.5, 0.5), GazeLabel(0.2, 0.3)
    labels = {("b", "v"): {n: centre if n in (0, 18) else point for n in clip.numbers}}
    reads = {"pair:0.3s@8:4096|replay:0.43": eval_mod.parse_read("pair:0.3s@8:4096|replay:0.43")}
    for initial_read, first in (("uniform", False), ("centre_warp", True)):
        ((_, settings, place, kind),) = eval_mod.build_dup_reads(
            reads, None, None, dict(replay=labels), initial_read=initial_read, episode_frames=2
        ).values()
        assert kind == "replay" and settings.initial_read == initial_read
        assert settings.sensor == SensorConfig(pixels=4096, alpha=0.43, radius=0.1)
        layouts, _ = place(clip, dict(video=["b", "v"]))
        assert [layout.fovea for layout in layouts] == [first, True, True, True]
        assert [layout.gaze for layout in layouts] == [(0.5, 0.5), (0.2, 0.3)] * 2


def test_a_learned_policy_with_another_initial_read_is_refused(monkeypatch):
    monkeypatch.setattr(eval_mod, "FoveatedEncoder", RecordingEncoder)
    predictor = SimpleNamespace(
        prior=(0.5, 0.5),
        nominal_dt=0.6,
        encoder=RecordingEncoder(),
        initial_read="uniform",
        decode_mode="greedy",
        sensor_transfer=None,
    )
    monkeypatch.setattr(eval_mod, "load_predictor", lambda *args, **kwargs: predictor)
    reads = {
        name: eval_mod.parse_read(f"pair:0.3s@8:4096|{name}:0.1") for name in ("gaze", "centre")
    }
    args = (reads, SimpleNamespace(device="cpu"), None, {}, dict(gaze="k.pt", centre="centre"))
    with pytest.raises(ValueError, match="trained with uniform resets"):
        eval_mod.build_dup_reads(*args, initial_read="centre_warp")
    built = eval_mod.build_dup_reads(*args, initial_read="uniform", episode_frames=3)
    assert built["gaze"][2].policy is predictor and built["gaze"][2].initial_read == "uniform"
    assert built["centre"][2].initial_read == "uniform"


def test_a_control_receipt_names_the_pair_packing_and_no_replay():
    matched = eval_mod.read_protocol_receipt(eval_mod.Loop(None, 3))
    assert matched["temporal_packing"] == NATIVE_PAIR
    assert matched["comparison_track"] == "shared_reader_mechanism"
    assert not matched["replay_control"]


def reporting_reader(monkeypatch, logits):
    monkeypatch.setattr(EmbeddedReader, "answer", lambda *args: [logits])
    reader = object.__new__(eval_mod.ReportingReader)
    outputs = reader.answer([], [], [])
    assert outputs[0] is logits
    return reader


def test_tiny_actual_margin_is_not_lost_in_export(monkeypatch):
    logits = torch.tensor([0.0, 1e-8], dtype=torch.float32)
    reader = reporting_reader(monkeypatch, logits)
    rows = [dict(uid="q", rotation=0, correct=1.0)]
    eval_mod.attach_option_outputs(rows, [dict(question_uid="q", options=["A. x", "B. y"])], reader)
    row = rows[0]
    assert row["prediction"] == "B"
    assert row["option_logp_exact"]["B"] > row["option_logp_exact"]["A"]
    assert round(row["option_logp_exact"]["A"], 6) == round(row["option_logp_exact"]["B"], 6)


def test_eval_reads_parse_compression_and_share_one_dense_encoding(tiny_stack, monkeypatch):
    read = "pair:0.6s@128:16384#x2.pool2"
    assert eval_mod.parse_read(read) == ("0.6s@128", 16384, "uniform", None)
    assert eval_mod.read_compression(read) == Compression(2, "pool", 2)
    assert eval_mod.read_compression("pair:0.6s@128:16384") is None
    assert eval_mod.read_name(read) == "pair_0.6s_at_128_16384__x2.pool2"
    for bad in (
        "pair:128:16384|fovea:0.26#x2.pool2",
        "pair:128:16384#x2.pool3",
    ):
        with pytest.raises(ValueError):
            eval_mod.parse_read(bad)
    encoder, reader = tiny_stack
    calls = []
    original = encoder.encode_frames
    monkeypatch.setattr(
        encoder, "encode_frames", lambda *a, **k: calls.append(1) or original(*a, **k)
    )
    records = [
        dict(
            question_uid="q",
            question="Which colour is the ball?",
            options=["A. red", "B. blue", "C. green", "D. yellow"],
            answer="B",
            task_type="mcq",
            meta={},
        )
    ]
    clip = Clip(pairs(3, 150, 260, seed=1), [0.0, 0.6, 1.2], [0, 9, 18], records)
    centre = torch.tensor([0.5, 0.5])

    def placements(clip, entry):
        sizes = [tuple(f.shape[-2:]) for f in clip.frames]
        return [encoder.layout(s, centre, False) for s in sizes], [centre] * len(sizes)

    cache, rows = {}, {}
    for spec in ("x2", "x2.pool2", "x2.rand25"):
        rows[spec] = eval_mod.dup_scores(
            reader,
            encoder,
            placements,
            clip,
            ("b", "v"),
            records,
            compression=Compression.parse(spec),
            encoded=(cache, "key"),
        )[0]
    assert len(calls) == 1
    assert rows["x2"]["visual_tokens"] == 180 and rows["x2.pool2"]["visual_tokens"] == 45
    assert rows["x2.rand25"]["compression"]["encoded_tokens"] == [60] * 3
    assert rows["x2.rand25"]["compression"]["vit_patches"] == 720


def stub_cli(monkeypatch, tmp_path, score_video, *flags):
    """evaluate.main on one manifest video with the model, reads and scoring stubbed."""
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(cohort()[0]) + "\n")
    output = tmp_path / "result"
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate",
            "--weights",
            "unused",
            "--initial-read",
            "uniform",
            "--manifest",
            str(manifest),
            "--out",
            str(output),
            "--reads",
            "pair:4:8192",
            *flags,
        ],
    )
    monkeypatch.setattr(eval_mod, "init_distributed", lambda *_, **__: (0, 1, "cpu"))
    monkeypatch.setattr(
        eval_mod,
        "load_qwen3",
        lambda *_: (SimpleNamespace(model=SimpleNamespace(visual=None)), None),
    )

    class Tower:
        def to(self, *_):
            return self

        def requires_grad_(self, *_):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(eval_mod, "FoveatedTower", lambda *_: Tower())
    monkeypatch.setattr(eval_mod, "ReportingReader", lambda *_: None)
    settings = eval_mod.ReadSettings(SensorConfig(pixels=8192, alpha=0.0), "uniform", 16)
    monkeypatch.setattr(
        eval_mod,
        "build_dup_reads",
        lambda *_, **__: {"pair:4:8192": (SimpleNamespace(), settings, None, "uniform")},
    )
    monkeypatch.setattr(eval_mod, "memoize_geometry", lambda _planner: nullcontext(lambda: None))
    monkeypatch.setattr(eval_mod, "score_video", score_video)
    return output


def failed(*_, **__):
    raise RuntimeError("decoder failed")


def test_cli_loads_an_adapter_whatever_base_it_records(monkeypatch, tmp_path, tiny_qwen):
    model, _ = tiny_qwen
    clean = copy.deepcopy(model)
    add_vision_lora(model, 2, 4)
    adapter = tmp_path / "adapter.pt"
    save_vision_lora(model, adapter, dict(rank=2, alpha=4, base_identity="another base"))
    output = stub_cli(monkeypatch, tmp_path, failed, "--vision-lora", str(adapter))
    monkeypatch.setattr(eval_mod, "load_qwen3", lambda *_: (clean, None))
    with pytest.raises(SystemExit, match="incomplete evaluation"):
        eval_mod.main()
    assert clean._ocula_vision_lora_id == file_hash(adapter)
    result = json.loads((output / "pair_4_8192.incomplete.json").read_text())
    assert result["vision_lora"]["meta"]["base_identity"] == "another base"


def test_cli_failure_writes_fixed_denominator_report_then_exits(monkeypatch, tmp_path, capsys):
    output = stub_cli(monkeypatch, tmp_path, failed)
    with pytest.raises(SystemExit, match="incomplete evaluation"):
        eval_mod.main()
    line = "pair_4_8192: acc 0.00 (0/2 questions answered), n/a visual tokens"
    assert line in capsys.readouterr().out.splitlines()
    assert not (output / "pair_4_8192.json").exists()  # no complete report
    text = (output / "pair_4_8192.incomplete.json").read_text()
    assert text.count("\n") == 1  # compact JSON, one line
    result = json.loads(text)
    assert not result["complete"] and result["summary"]["overall"]["n"] == 2
    assert result["summary"]["coverage"]["fraction"] == 0
    assert result["failures"][0]["question_uids"] == ["q0", "q1"]
    assert "weights_identity" not in result
    assert result["execution_runtime"]["requested"] == "auto"
    assert result["execution_runtime"]["name"] == "reference"
    assert "compiled_flow" not in result["execution_runtime"]["ranks"][0]


def test_cli_prints_each_reads_accuracy_and_tokens(monkeypatch, tmp_path, capsys):
    def score(video, *_, **__):
        rows = [
            dict(
                uid=record["question_uid"],
                bench=video["bench"],
                video=video["video_id"],
                correct=float(i == 0),
                visual_tokens=64 + 3 * i,
                seconds=1.0,
            )
            for i, record in enumerate(video["records"])
        ]
        return {"pair:4:8192": rows}

    output = stub_cli(monkeypatch, tmp_path, score)
    eval_mod.main()
    assert (output / "pair_4_8192.json").exists()
    line = "pair_4_8192: acc 50.00 (2/2 questions answered), 65.5 visual tokens"
    assert line in capsys.readouterr().out.splitlines()


def test_compiled_flow_wraps_the_reference_scoring(monkeypatch, tmp_path, capsys):
    original, seen = geometry._flow, []

    def score(*_, **__):
        seen.append(geometry._flow is not original)
        failed()

    output = stub_cli(monkeypatch, tmp_path, score, "--compiled-flow")
    with pytest.raises(SystemExit, match="incomplete evaluation"):
        eval_mod.main()
    assert seen == [True] and geometry._flow is original
    result = json.loads((output / "pair_4_8192.incomplete.json").read_text())
    assert result["execution_runtime"]["ranks"][0]["compiled_flow"]["calls"] == 0
    stub_cli(monkeypatch, tmp_path, score, "--compiled-flow", "--runtime", "fast")
    with pytest.raises(SystemExit) as error:
        eval_mod.main()
    assert error.value.code == 2 and "--runtime fast" in capsys.readouterr().err
