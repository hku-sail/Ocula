"""The Predictor's training loop (ocula.training.predictor): its configuration, pair windows and
visits, one visit's update, mirroring, checkpoints, the
optimizer and building the Predictor."""

import copy
import json
import math
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from ocula.data.acquisition import Clip
from ocula.data.labels import GazeLabel
from ocula.data.pairs import pair_clip_drop_tail
from ocula.models.geometry import SensorConfig
from ocula.models.lora import add_vision_lora, save_vision_lora, vision_lora_named_parameters
from ocula.models.predictor import HEAD_MODULES, GazePredictor, GazePredictorConfig
from ocula.models.qwen3 import FoveatedEncoder
from ocula.models.tower import FoveatedTower
from ocula.rollout import AcquisitionLoop
from ocula.training import predictor as tr
from ocula.training.predictor import (
    CHECKPOINT_KIND,
    PredictorConfig,
    PredictorOptimizer,
    fit_episode,
)
from ocula.utils import file_hash
from tests.fakes import frames, gaze_predictor, predictor, release, run, warp_predictor


@pytest.mark.parametrize("pairs,window", [(16, [0, 18, 36]), (2, [18, 36])])
def test_a_run_trains_on_semantic_points_and_saves_a_checkpoint_of_its_contract(
    tmp_path, monkeypatch, pairs, window
):
    out, (episode,) = run(tmp_path, monkeypatch, episode_frames=pairs)
    assert episode["window"] == window and episode["position_labelled"] == 1
    assert {"loss", "forced", "free_c1_distance", "tokens_per_frame"} <= set(episode)
    status = json.loads((out / "status.json").read_text())
    assert status["step"] == 1 and status["complete"]
    saved = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    assert saved["kind"] == CHECKPOINT_KIND
    assert "predictor" in saved["contract"]
    assert tr.load_checkpoint(predictor(), out / "last.pt")["step"] == 1
    assert json.loads((out / "config.json").read_text())["world"] == 1


def test_nominal_dt_must_be_the_pair_clock(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="twice the manifest"):
        run(tmp_path, monkeypatch, nominal_dt=0.3)


@pytest.mark.parametrize("hflip", [0.0, 1.0])
def test_hflip_mirrors_visits_by_its_chance_and_logs_it(tmp_path, monkeypatch, hflip):
    seen = []
    original = tr.fit_episode

    def episode(predictor, clip, labels, *args, **kwargs):
        seen.append(labels[27].x)
        return original(predictor, clip, labels, *args, **kwargs)

    monkeypatch.setattr(tr, "fit_episode", episode)
    _, episodes = run(tmp_path, monkeypatch, steps=2, hflip=hflip)
    if hflip:
        assert all(e["hflip"] for e in episodes) and seen == [pytest.approx(0.7)] * 2
    else:
        assert all("hflip" not in e for e in episodes) and seen == [0.3, 0.3]


@pytest.mark.parametrize("keep,kept", [(0, [1]), (1, [1, 3]), (5, [1, 2, 3])])
def test_rotation_keeps_the_newest_step_files_besides_the_retained_ones(
    tmp_path, monkeypatch, keep, kept
):
    out, _ = run(
        tmp_path, monkeypatch, steps=3, save_every=1, keep_checkpoints=keep, retain_steps=(1,)
    )
    assert sorted(p.name for p in out.glob("step*.pt")) == [f"step{s:07d}.pt" for s in kept]


def test_resume_continues_the_same_run_and_refuses_a_changed_one(tmp_path, monkeypatch):
    out, _ = run(tmp_path, monkeypatch, steps=2, stop_after=1)
    assert json.loads((out / "status.json").read_text()) == dict(step=1, complete=False)
    _, labels = release(tmp_path)
    config = PredictorConfig(
        manifest="m",
        weights="w",
        labels=str(labels),
        steps=2,
        batch_videos=1,
        nominal_dt=0.6,
    )
    with pytest.raises(ValueError, match="resume changed"):
        tr.train_predictor(PredictorConfig(**{**config.__dict__, "lr": 1e-3}), out, resume=True)
    checkpoint = out / "last.pt"
    saved = torch.load(checkpoint, weights_only=True)
    torch.save(dict(saved, contract={**saved["contract"], "nominal_dt": 9.0}), checkpoint)
    with pytest.raises(ValueError, match="another contract"):
        tr.train_predictor(config, out, resume=True)
    torch.save(dict(saved, rng=saved["rng"] * 2), checkpoint)
    with pytest.raises(ValueError, match="world size"):
        tr.train_predictor(config, out, resume=True)
    torch.save(saved, checkpoint)
    tr.train_predictor(config, out, resume=True)
    assert json.loads((out / "status.json").read_text())["step"] == 2


RANKED = dict(candidates="c.jsonl", candidate_objective="ranked_set", sft_routing_target="cell")


@pytest.mark.parametrize(
    "settings,error",
    [
        (dict(hflip=0.5, prior=(0.4, 0.5)), "hflip"),
        (dict(initial_read="centre_warp", prior=(0.4, 0.5)), "centred prior"),
        (dict(initial_read="centre_warp", sensor=SensorConfig(alpha=0.0)), "positive alpha"),
        (dict(eval_every=10), "frozen DEV"),
        (dict(pair_teacher_forcing_final=0.0), "scheduled teacher forcing"),
        (dict(pair_teacher_forcing_decay_steps=5000), "scheduled teacher forcing"),
        (dict(candidates="c.jsonl"), "only ranked_set"),
        (dict(candidate_objective="ranked_set", sft_routing_target="cell"), "candidates file"),
        (dict(RANKED, rollout_mode="ranked_ior"), "greedy decoding"),
        (dict(RANKED, sft_routing_target="gaussian"), "cell routing"),
        (dict(initial_read="center_warp"), "initial_read must be one of"),
        (dict(rollout_mode="sample"), "rollout_mode must be one of"),
        (dict(window_sampling="cylce"), "window_sampling must be one of"),
        (dict(candidate_objective="ranked"), "candidate_objective must be one of"),
        (dict(sft_routing_target="box"), "sft_routing_target must be one of"),
    ],
)
def test_invalid_settings_fail_at_construction(settings, error):
    with pytest.raises(ValueError, match=error):
        PredictorConfig(manifest="m", weights="w", **settings)


@pytest.mark.parametrize(
    "step,expected", [(0, 0.5), (2500, 0.25), (4999, 0.0001), (5000, 0.0), (9999, 0.0)]
)
def test_teacher_forcing_decays_with_the_global_update_count(step, expected):
    config = PredictorConfig(
        manifest="m",
        weights="w",
        pair_teacher_forcing=0.5,
        pair_teacher_forcing_final=0.0,
        pair_teacher_forcing_decay_steps=5000,
    )
    assert config.teacher_forcing_at(step) == pytest.approx(expected)


def test_the_optimizer_groups_the_head_modules_apart():
    loop = predictor()
    groups = PredictorOptimizer(
        loop.predictor, lr=1e-3, head_lr=1e-4, clip=1.0, head_clip=1.0, weight_decay=0.0
    ).groups
    named = {id(p): name for name, p in loop.predictor.named_parameters()}
    assert {named[id(p)].split(".")[0] for p in groups["head"]} == set(HEAD_MODULES)
    assert not {named[id(p)].split(".")[0] for p in groups["shared"]} & set(HEAD_MODULES)
    assert sum(map(len, groups.values())) == len(list(loop.predictor.parameters()))


def test_step_returns_the_pre_clip_norm_of_each_group():
    loop = predictor()
    adam = PredictorOptimizer(
        loop.predictor, lr=1e-3, head_lr=1e-4, clip=1.0, head_clip=1.0, weight_decay=0.0
    )
    for parameter in adam.parameters:
        parameter.grad = torch.full_like(parameter, 10.0)
    norms = adam.step()
    for name, group in adam.groups.items():
        expected = math.sqrt(sum(100.0 * p.numel() for p in group))
        assert norms[name] == pytest.approx(expected, rel=1e-5)


def test_build_predictor_passes_taps_and_settings_without_loading_weights(monkeypatch):
    fake = predictor()
    model = SimpleNamespace(
        model=SimpleNamespace(visual=SimpleNamespace(config=SimpleNamespace(hidden_size=32)))
    )
    monkeypatch.setattr(tr, "load_qwen3", lambda *args: (model, None))
    monkeypatch.setattr(tr, "weights_identity", lambda _: "test_weights")
    monkeypatch.setattr(tr, "FoveatedTower", lambda _: torch.nn.Identity())
    observed = {}

    def encoder(*args, **kwargs):
        observed.update(kwargs)
        return fake.encoder

    monkeypatch.setattr(tr, "FoveatedEncoder", encoder)
    config = PredictorConfig(
        manifest="m",
        weights="w",
        predictor_dim=16,
        predictor_heads=2,
        ffn_mult=2,
        tap_blocks=(18,),
    )
    built = tr.build_predictor(config, torch.device("cpu"))
    assert observed == dict(weights_id="test_weights", tap_blocks=(18,))
    assert built.predictor.config == config.predictor_config(32)
    assert built.prior == config.prior and built.nominal_dt == config.nominal_dt


def test_build_predictor_reads_the_adapter_at_another_pixel_budget_but_not_another_sensor(
    monkeypatch,
):
    fake = predictor()
    model = SimpleNamespace(
        model=SimpleNamespace(visual=SimpleNamespace(config=SimpleNamespace(hidden_size=32)))
    )
    monkeypatch.setattr(tr, "load_qwen3", lambda *args: (model, None))
    monkeypatch.setattr(tr, "weights_identity", lambda _: "test_weights")
    monkeypatch.setattr(tr, "FoveatedTower", lambda _: torch.nn.Identity())
    monkeypatch.setattr(tr, "FoveatedEncoder", lambda *args, **kwargs: fake.encoder)
    contract = dict(
        sensor=dict(pixels=32768, alpha=0.43, radius=0.1),
        alpha_range=[0.05, 0.43],
        observation_unit="native_pair",
    )
    meta = dict(base_identity="test_weights", contract=contract)
    monkeypatch.setattr(tr, "load_vision_lora", lambda *args, **kwargs: meta)
    config = PredictorConfig(
        manifest="m", weights="w", vision_lora="lora.pt", predictor_dim=16, predictor_heads=2
    )
    for pixels in (8192, 16384, 32768):
        tr.build_predictor(replace(config, sensor=replace(config.sensor, pixels=pixels)), "cpu")
    with pytest.raises(ValueError, match="predictor sensor"):
        tr.build_predictor(replace(config, sensor=replace(config.sensor, radius=0.2)), "cpu")
    with pytest.raises(ValueError, match="predictor sensor"):
        tr.build_predictor(replace(config, sensor=replace(config.sensor, alpha=0.5)), "cpu")


STAMPS = [0.0, 1.2, 2.4, 3.6]


NUMBERS = [0, 36, 72, 108]


CONFIG = PredictorConfig(manifest="m", weights="w", labels="l")


def point(x, y):
    return GazeLabel(x, y)  # a teacher's point: read as a fovea there


def uniform():
    return GazeLabel(fovea=False)


def test_an_episode_accumulates_a_scaled_gradient():
    loop = predictor()
    clip = pair_clip_drop_tail(
        Clip(frames(6), [0.6 * k for k in range(6)], [36 * k for k in range(6)], [])
    )
    labels = {72: point(0.3, 0.3), 144: point(0.7, 0.6)}
    fit_episode(loop, clip, labels, CONFIG, scale=1.0, generator=torch.Generator().manual_seed(0))
    grad = loop.predictor.routing_head.weight.grad
    assert grad is not None
    full = grad.clone()
    loop.predictor.zero_grad()
    metrics = fit_episode(
        loop, clip, labels, CONFIG, scale=0.5, generator=torch.Generator().manual_seed(0)
    )
    torch.testing.assert_close(loop.predictor.routing_head.weight.grad, full * 0.5)
    assert metrics["position_labelled"] == 2 and metrics["frames"] == 3
    assert metrics["tokens_per_frame"] > 0


def test_mirrored_flips_the_frames_and_every_label_left_right():
    clip = Clip(frames(), STAMPS, NUMBERS, [dict(question_uid="q")])
    labels = {36: point(0.3, 0.25), 72: uniform(), 108: point(0.9, 0.6)}
    flipped, flabels = tr.mirrored(clip, labels)
    for a, b in zip(clip.frames, flipped.frames, strict=True):
        torch.testing.assert_close(b, a.flip(-1))
    assert (flipped.stamps, flipped.numbers, flipped.records) == (
        clip.stamps,
        clip.numbers,
        clip.records,
    )
    assert flabels[36] == point(0.7, 0.25) and flabels[72] == uniform()
    assert flabels[108].x == pytest.approx(0.1)


@pytest.mark.parametrize("change", ["predictor", "initial_read", "vision_lora_id"])
def test_a_checkpoint_loads_only_under_its_own_contract(tmp_path, change):
    loop = warp_predictor()
    path = tmp_path / "predictor.pt"
    torch.save(
        dict(
            kind=CHECKPOINT_KIND,
            contract=loop.contract(),
            state_dict=loop.predictor.state_dict(),
        ),
        path,
    )
    tr.load_checkpoint(loop, path)
    if change == "predictor":
        loop.predictor = gaze_predictor(routing=5)
    elif change == "initial_read":
        loop.initial_read = "uniform"
    else:
        identity = loop.encoder.identity()
        loop.encoder.identity = lambda: dict(identity, vision_lora_id="another-reader")
    with pytest.raises(ValueError, match="another contract"):
        tr.load_checkpoint(loop, path)


@pytest.mark.parametrize("fault", ["dtype", "shape", "missing"])
def test_invalid_state_leaves_the_existing_predictor_untouched(tmp_path, fault):
    loop = warp_predictor()
    original = {key: value.clone() for key, value in loop.predictor.state_dict().items()}
    state = {key: value + 1 for key, value in original.items()}
    last = next(reversed(state))
    if fault == "dtype":
        state[last] = state[last].double()
    elif fault == "shape":
        state[last] = state[last].unsqueeze(0)
    else:
        del state[last]
    path = tmp_path / "bad.pt"
    torch.save(dict(kind=CHECKPOINT_KIND, contract=loop.contract(), state_dict=state), path)
    with pytest.raises(ValueError, match=r"predictor (tensor|state keys)"):
        tr.load_checkpoint(loop, path)
    assert all(
        torch.equal(value, original[key]) for key, value in loop.predictor.state_dict().items()
    )


def test_checkpoint_loads_strictly_through_both_entries(tiny_stack, tmp_path, monkeypatch):
    encoder, _ = tiny_stack
    torch.manual_seed(19)
    model = GazePredictor(
        GazePredictorConfig(
            feature_dim=64, dim=16, heads=2, frequencies=2, memory_slots=2, visit_grid=4
        )
    )
    with torch.no_grad():
        model.routing_head.weight.normal_(std=0.05)
    trained = AcquisitionLoop(
        model,
        encoder,
        nominal_dt=0.6,
        initial_read="centre_warp",
        decode_mode="ranked_ior",
        ior_dwell=2,
        ior_radius=0.15,
    )
    current_contract = trained.contract()
    path = tmp_path / "current.pt"
    torch.save(
        dict(kind=CHECKPOINT_KIND, contract=current_contract, state_dict=model.state_dict()), path
    )
    checkpoint_hash = file_hash(path)

    loads = []
    real_load = torch.load

    def counting_load(*args, **kwargs):
        loads.append((args, kwargs))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", counting_load)

    fresh = AcquisitionLoop(
        GazePredictor(model.config),
        encoder,
        nominal_dt=0.6,
        initial_read="centre_warp",
        decode_mode="ranked_ior",
        ior_dwell=2,
        ior_radius=0.15,
    )
    payload = tr.load_checkpoint(fresh, path)
    assert len(loads) == 1
    assert payload["kind"] == CHECKPOINT_KIND
    assert payload["contract"] == current_contract
    assert all(
        torch.equal(fresh.predictor.state_dict()[k], v) for k, v in model.state_dict().items()
    )

    loads.clear()
    restored, restored_payload = tr.loop_from_checkpoint(
        path, encoder.model, encoder.tower, device="cpu"
    )
    assert len(loads) == 1
    assert restored_payload["kind"] == CHECKPOINT_KIND
    assert restored.contract() == current_contract
    assert all(
        torch.equal(restored.predictor.state_dict()[k], v) for k, v in model.state_dict().items()
    )

    assert file_hash(path) == checkpoint_hash


@pytest.mark.parametrize(
    ("mutator", "error"),
    [
        (lambda p: "not-a-dict", "invalid predictor checkpoint header"),
        (lambda p: dict(p, contract="not-a-dict"), "invalid predictor checkpoint header"),
        (lambda p: dict(p, kind="unknown_v99"), "invalid predictor checkpoint header"),
        (
            lambda p: dict(p, contract=dict(p["contract"], training_decoder={"mode": "unknown"})),
            "invalid predictor checkpoint decoder",
        ),
        (
            lambda p: dict(p, contract=dict(p["contract"], nominal_dt=float("nan"))),
            "Out of range float",
        ),
        (
            lambda p: dict(
                p,
                contract={k: v for k, v in p["contract"].items() if k != "predictor"},
            ),
            "invalid predictor checkpoint header",
        ),
        (
            lambda p: dict(
                p,
                contract=dict(p["contract"], extra=p["contract"]["predictor"]),
            ),
            "another contract",
        ),
        (
            lambda p: dict(
                p,
                kind=CHECKPOINT_KIND,
                contract={
                    **{k: v for k, v in p["contract"].items() if k != "predictor"},
                    "unrecognized": p["contract"]["predictor"],
                },
            ),
            "invalid predictor checkpoint header",
        ),
        (
            lambda p: dict(p, contract=dict(p["contract"], reset_version="other_reset_v9")),
            "another contract",
        ),
        (
            lambda p: dict(
                p,
                contract=dict(
                    p["contract"],
                    encoder=dict(p["contract"]["encoder"], vision_lora_id="other-adapter"),
                ),
            ),
            r"another contract \(differs in: encoder\.vision_lora_id\)",
        ),
        (
            lambda p: dict(
                p,
                contract=dict(
                    p["contract"],
                    encoder=dict(p["contract"]["encoder"], unexpected_mode="legacy"),
                ),
            ),
            "another contract",
        ),
    ],
)
def test_checkpoint_entries_reject_malformed_headers_and_mismatched_contracts(
    tiny_stack, tmp_path, mutator, error
):
    encoder, _ = tiny_stack
    model = GazePredictor(
        GazePredictorConfig(
            feature_dim=64, dim=16, heads=2, frequencies=2, memory_slots=2, visit_grid=4
        )
    )
    loop = AcquisitionLoop(model, encoder, nominal_dt=0.6, initial_read="centre_warp")
    base = dict(kind=CHECKPOINT_KIND, contract=loop.contract(), state_dict=model.state_dict())
    path = tmp_path / "bad.pt"
    torch.save(mutator(copy.deepcopy(base)), path)
    with pytest.raises(ValueError, match=error):
        tr.load_checkpoint(loop, path)
    with pytest.raises(ValueError, match=error):
        tr.loop_from_checkpoint(path, encoder.model, encoder.tower, device="cpu")


def test_window_cycle_exhausts_legal_starts_and_resumes_statelessly():
    starts = list(range(0, 62, 2))

    def draw(visit):
        return tr.window_start(starts, seed=47, video=("source", "v"), visit=visit)

    sequence = [draw(visit) for visit in range(3 * len(starts))]
    for cycle in range(3):
        assert sorted(sequence[cycle * len(starts) : (cycle + 1) * len(starts)]) == starts
    assert sequence[17:] == [draw(visit) for visit in range(17, len(sequence))]
    assert tr.window_start([0], seed=47, video=("s", "v"), visit=100) == 0


def test_visit_uses_episode_visit_and_only_even_labelled_pair_windows(monkeypatch):
    rows = [dict(frame_index=k, pts=k * 0.3) for k in range(14)]
    entry = dict(video=["s", "v"], plan=dict(selected=rows, reader_indices=list(range(14))))
    labels = {4: GazeLabel(0.2, 0.3), 10: GazeLabel(0.6, 0.7)}
    config = tr.PredictorConfig(
        manifest="m",
        weights="w",
        initial_read="centre_warp",
        window_sampling="cycle",
        sensor=SensorConfig(alpha=0.43),
        nominal_dt=0.6,
        episode_frames=3,
        decode_threads=1,
    )
    selected = []

    def window(entry, first, count, threads):
        assert threads == 1 and first % 2 == 0
        selected.append(first)
        return Clip(
            frames(count),
            [k * 0.3 for k in range(first, first + count)],
            list(range(first, first + count)),
            [],
        )

    monkeypatch.setattr(tr, "load_acquisition_window", window)
    for visit in range(5):
        tr.load_window(entry, labels, config, 0.0, episode_visit=visit)
    assert sorted(selected[:4]) == [0, 2, 6, 8]
    assert selected[4] in selected[:4]


def test_predictor_contract_records_the_ior_decoder_and_the_reader_adapter(tiny_stack):
    encoder, _ = tiny_stack
    encoder.model._ocula_vision_lora_id = "adapterA"
    model = GazePredictor(GazePredictorConfig(feature_dim=64, dim=16, heads=2))
    loop = AcquisitionLoop(model, encoder, nominal_dt=0.6, decode_mode="ranked_ior")
    assert (
        loop.contract()["encoder"]["vision_lora_id"] == "adapterA"
        and loop.contract()["training_decoder"]["dwell"] == 3
    )


def test_build_predictor_loads_the_vision_lora_frozen_and_merged(tiny_qwen, tmp_path, monkeypatch):
    model, processor = tiny_qwen
    clean = copy.deepcopy(model).requires_grad_(False)
    sensor = SensorConfig(pixels=16384, alpha=0.26, radius=0.1)
    contract = dict(sensor=asdict(sensor), alpha_range=[0.26, 0.43], observation_unit="native_pair")
    add_vision_lora(model, 2, 4)
    with torch.no_grad():
        for name, parameter in vision_lora_named_parameters(model):
            if "lora_B" in name:
                parameter.fill_(0.005)
    lora = tmp_path / "lora.pt"
    save_vision_lora(
        model, lora, dict(rank=2, alpha=4, base_identity="tiny", contract=contract, step=5000)
    )
    reference = FoveatedEncoder(
        model,
        FoveatedTower(model.model.visual),
        sensor,
        weights_id="tiny",
        tap_blocks=(2, 1),
    )
    monkeypatch.setattr(tr, "load_qwen3", lambda *args: (copy.deepcopy(clean), processor))
    monkeypatch.setattr(tr, "weights_identity", lambda _: "tiny")
    cfg = tr.PredictorConfig(
        manifest="unused",
        weights="unused",
        sensor=sensor,
        vision_lora=str(lora),
        tap_blocks=(2, 1),
        episode_frames=16,
        nominal_dt=0.6,
        rollout_mode="ranked_ior",
    )
    loop = tr.build_predictor(cfg, torch.device("cpu"))
    assert loop.predictor.config.feature_dim == 2 * model.config.vision_config.hidden_size
    assert loop.encoder.identity()["vision_lora_id"] == file_hash(lora)
    assert not any(p.requires_grad for p in loop.encoder.model.parameters())
    frame = torch.stack(frames(2))
    gaze = torch.tensor([0.3, 0.6])
    with torch.no_grad():
        a = reference.encode(frame, gaze, True)
        b = loop.encoder.encode(frame, gaze, True)
    for name in ("features", "deep", "embeds"):
        torch.testing.assert_close(getattr(a, name), getattr(b, name), atol=1e-4, rtol=1e-4)
    loop.encoder.reader_outputs = False
    with torch.no_grad():
        early = loop.encoder.encode(frame, gaze, True)
    torch.testing.assert_close(early.deep, b.deep, atol=0, rtol=0)
