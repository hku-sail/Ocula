"""Gaze-only execution preserves the real tiny-Qwen loop and the common tower."""

import pytest
import torch

from ocula.data.mcq import answer_token_ids
from ocula.models.predictor import Action
from ocula.models.qwen3 import Observation
from ocula.rollout import AcquisitionLoop
from ocula.runtime import gaze
from tests.fakes import pairs, same


def image(seed=0):
    """A native pair of two random frames."""
    return pairs(1, 64, 96, seed)[0]


def eager(predictor, *args, **kwargs):
    """The predictor's own forward, standing in for its CUDA graphs on the CPU."""
    return predictor(*args, **kwargs)


def test_exact_closed_loop_features_deepstack_and_reader_logits(tiny_stack, tiny_predictor):
    encoder, reader = tiny_stack
    loop = tiny_predictor
    frames = [image(seed) for seed in range(3)]
    stamps = [0.0, 0.3, 0.65]
    answers = answer_token_ids(reader.tokenizer, ("A", "B"))
    identity = loop.contract()
    weights = {name: tensor.clone() for name, tensor in encoder.tower.state_dict().items()}
    absorb_flags = []
    handle = loop.predictor.register_forward_hook(
        lambda _module, _args, kwargs, _output: absorb_flags.append(kwargs["readout"]),
        with_kwargs=True,
    )
    try:
        with torch.no_grad():
            before = loop.rollout(frames, stamps, mode="greedy")
            logits_before = reader.option_logits(
                before.observations, stamps, "What happens?", answers
            )
            absorb_flags.clear()
            after = gaze.inference_policy(loop, eager).rollout(frames, stamps, mode="greedy")
            logits_after = reader.option_logits(
                after.observations, stamps, "What happens?", answers
            )
        assert absorb_flags == [True, True, False]
        assert loop.contract() == identity
        same(before, after)
        same(logits_before, logits_after)
        for name, tensor in encoder.tower.state_dict().items():
            same(weights[name], tensor)
    finally:
        handle.remove()


def test_no_observation_cpu_snapshot_or_across_time_batching(
    tiny_stack, tiny_predictor, monkeypatch
):
    encoder, _reader = tiny_stack
    loop = tiny_predictor
    frames = [image(seed) for seed in range(3)]
    calls = []
    original = encoder.encode_frames

    def record(frames, layouts, fixations, **kwargs):
        calls.append((len(frames), layouts[0].gaze))
        return original(frames, layouts, fixations, **kwargs)

    def forbidden(_observation):
        raise AssertionError("gaze runtime must not snapshot observations to CPU")

    monkeypatch.setattr(encoder, "encode_frames", record)
    monkeypatch.setattr(Observation, "cpu", forbidden)
    with torch.no_grad():
        trajectory = gaze.inference_policy(loop, eager).rollout(
            frames, [0.0, 0.3, 0.6], mode="greedy"
        )
    assert [count for count, _gaze in calls] == [1, 1, 1]
    assert calls[1][1] == tuple(trajectory.actions[0].fixation.tolist())


def test_greedy_rollout_computes_each_distribution_once_without_reference_bookkeeping(
    tiny_predictor, monkeypatch
):
    loop = tiny_predictor
    predictor = loop.predictor
    computed = []
    original = predictor.position_distribution

    def count(out):
        computed.append(out)
        return original(out)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("greedy decisions use the packet and the CPU visit index")

    monkeypatch.setattr(predictor, "position_distribution", count)
    monkeypatch.setattr(predictor, "decide", forbidden)
    monkeypatch.setattr(predictor, "advance", forbidden)
    with torch.no_grad():
        trajectory = gaze.inference_policy(loop, eager).rollout(
            [image(seed) for seed in range(3)], [0.0, 0.3, 0.6], mode="greedy"
        )
    assert len(computed) == len(trajectory.distributions) == 2


@pytest.mark.parametrize("xy", [(0.0, 1.0), (-0.1, 1.1), (0.25 - 1e-10, 0.5 + 1e-10)])
@pytest.mark.parametrize("fovea", [True, False])
def test_visit_index_cast_and_boundaries_equal_reference(tiny_stack, tiny_predictor, xy, fovea):
    encoder, _reader = tiny_stack
    predictor = tiny_predictor.predictor
    with torch.no_grad():
        observation = encoder.encode(image(), torch.tensor([0.5, 0.5]), False)
        state = predictor.initial_state(torch.tensor([0.5, 0.5]))
        _out, memory, visits = predictor(observation, state, dt=0.0, horizon=0.3, elapsed=0.0)
        action = Action(torch.tensor(xy, dtype=torch.float64), fovea=fovea)
        before = predictor.advance(state, action, memory, visits)
        after = gaze.InferencePredictor(predictor, eager).advance(state, action, memory, visits)
    for name in ("memory", "visits", "last_action"):
        same(getattr(before, name), getattr(after, name))


def test_distribution_cache_tracks_output_edits_and_inference_tensors(tiny_stack, tiny_predictor):
    encoder, _reader = tiny_stack
    predictor = tiny_predictor.predictor
    with torch.no_grad():
        observation = encoder.encode(image(), torch.tensor([0.5, 0.5]), False)
        state = predictor.initial_state(torch.tensor([0.5, 0.5]))
        out, _memory, _visits = predictor(observation, state, dt=0.0, horizon=0.3, elapsed=0.0)
        view = gaze.InferencePredictor(predictor, eager)
        first = view.position_distribution(out)
        assert view.position_distribution(out) is first
        out["routing"].add_(torch.arange(len(out["routing"])))
        edited = view.position_distribution(out)
        same(edited.cell_log_probs, predictor.position_distribution(out).cell_log_probs)
        assert edited is not first
        view(observation, state, dt=0.0, horizon=0.3, elapsed=0.0)
        assert view.position_distribution(out) is not edited  # a new observation forgets it
        with torch.inference_mode():
            unversioned = {key: value.clone() for key, value in out.items()}
            uncached = view.position_distribution(unversioned)
            assert view.position_distribution(unversioned) is not uncached


def test_inference_policy_keeps_every_setting_and_the_ranked_ior_decoder(
    tiny_stack, tiny_predictor
):
    encoder, _reader = tiny_stack
    loop = AcquisitionLoop(
        tiny_predictor.predictor,
        encoder,
        nominal_dt=0.6,
        prior=(0.25, 0.75),
        decode_mode="ranked_ior",
        ior_dwell=1,
        ior_radius=0.4,
        initial_read="centre_warp",
    )
    optimized = gaze.inference_policy(loop, eager)

    def settings(p):
        hidden = ("predictor", "encoder", "training")
        return {k: v for k, v in vars(p).items() if not k.startswith("_") and k not in hidden}

    assert settings(optimized) == settings(loop)
    frames, stamps = [image(i) for i in range(4)], [0.0, 0.6, 1.2, 1.8]
    with torch.no_grad():
        before = loop.rollout(frames, stamps, mode="ranked_ior")
        after = optimized.rollout(frames, stamps, mode="ranked_ior")
    same(before, after)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_greedy_packet_keeps_ties_extreme_latents_and_original_cpu_float64_math(
    tiny_predictor, dtype
):
    predictor = tiny_predictor.predictor
    out = dict(
        routing=torch.tensor([1.0, 1.0, -2.0], dtype=dtype),
        base=torch.tensor([[-80.0, 80.0], [0.33333, -0.77777], [3.0, -2.0]], dtype=dtype),
        delta=torch.zeros(3, 2, dtype=dtype),
        raw_sigma=torch.ones(3, 2, dtype=dtype),
        lower=torch.tensor([[0.0, 0.5], [0.0, 0.0], [0.5, 0.0]]),
        width=torch.full((3, 2), 0.5),
    )
    with torch.no_grad():
        state = predictor.initial_state(torch.tensor([0.5, 0.5]))
        before = predictor.decide(out, state)
        after = gaze.InferencePredictor(predictor, eager).decide(out, state)
    assert before.cell == after.cell == 0
    same(before.fixation, after.fixation)
    same(before.latent, after.latent)
