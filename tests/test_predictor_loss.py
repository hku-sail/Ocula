"""The Predictor's losses (ocula.training.predictor_loss): the ranked candidate objective,
candidate files, and teacher-forced native-pair episodes along actual rendered, recurrent reads."""

import json
import math
from dataclasses import asdict

import pytest
import torch

from ocula.config import load_config
from ocula.data.acquisition import Clip
from ocula.data.labels import GazeLabel
from ocula.data.pairs import pair_clip_drop_tail
from ocula.models.predictor import GazePredictor, GazePredictorConfig, PositionDistribution
from ocula.rollout import AcquisitionLoop
from ocula.training.predictor import PredictorConfig, fit_episode
from ocula.training.predictor_loss import (
    load_candidates,
    mirror_candidates,
    pair_episode,
    ranked_candidates,
    ranked_supervision,
    routing_target,
)
from ocula.utils import atomic_json, seeded
from tests.fakes import NUMBERS, STAMPS, cells, frames, predictor, warp_predictor


def test_rank_prior_uses_order_and_ties_without_importance_calibration():
    values = [(0.1, 0.45, 5, 0), (0.4, 0.45, 4, 1), (0.7, 0.45, 3, 0)]
    _, weights = ranked_candidates(values)
    torch.testing.assert_close(weights, torch.tensor([6, 3, 2], dtype=torch.float64) / 11)
    remapped = [(x, y, {5: 1000, 4: 7, 3: -9}[rank], changing) for x, y, rank, changing in values]
    torch.testing.assert_close(ranked_candidates(remapped)[1], weights, atol=0, rtol=0)
    tied = [(*values[0][:2], 5, 0), (*values[1][:2], 5, 1), values[2]]
    _, weights = ranked_candidates(tied)
    torch.testing.assert_close(weights, torch.tensor([9, 9, 4], dtype=torch.float64) / 22)


def test_full_cell_routing_gives_alternatives_mass_and_matches_greedy_units():
    model, out, distribution = cells()
    candidates = [(0.11, 0.44, 5, 0), (0.4, 0.46, 4, 0), (0.7, 0.47, 3, 0)]
    routing, coordinate, stats = ranked_supervision(model, distribution, candidates)
    gradient = torch.autograd.grad(routing, out["routing"], retain_graph=True)[0]
    target = torch.tensor([6 / 11, 3 / 11, 2 / 11, 0])
    torch.testing.assert_close(gradient, distribution.cell_log_probs.exp() - target)
    assert gradient[0] > 0 and bool((gradient[1:3] < 0).all())
    coordinate.backward()
    assert torch.isfinite(out["delta"].grad).all()
    assert bool((out["delta"].grad[:3].abs().sum(-1) > 0).all())
    assert out["delta"].grad[3].abs().sum() == 0
    assert stats["candidate_target_cells"] == 3
    assert stats["candidate_c1_mass"] == pytest.approx(6 / 11)


def test_single_candidate_matches_hard_cell_and_existing_coordinate_gradients():
    model, out, distribution = cells()
    point = (0.4, 0.46)
    routing, coordinate, stats = ranked_supervision(model, distribution, [(*point, 5, 0)])
    action = model.action_at(point, distribution)
    expected = -(model.log_prob(distribution, action) - distribution.cell_log_probs[action.cell])
    torch.testing.assert_close(routing, -distribution.cell_log_probs[action.cell], atol=0, rtol=0)
    parameters = (out["delta"], out["raw_sigma"])
    actual_gradient = torch.autograd.grad(coordinate, parameters, retain_graph=True)
    expected_gradient = torch.autograd.grad(expected, parameters, retain_graph=True)
    for actual, reference in zip(actual_gradient, expected_gradient, strict=True):
        torch.testing.assert_close(actual, reference)
    assert torch.autograd.grad(coordinate, out["routing"], allow_unused=True)[0] is None
    assert stats["candidate_c1_mass"] == 1


def test_duplicate_points_ties_and_changing_do_not_bias_supervision():
    model, _, distribution = cells()
    candidates = [(0.1, 0.45, 5, 0), (0.4, 0.46, 4, 1), (0.7, 0.47, 4, 0)]
    expected = ranked_supervision(model, distribution, candidates)
    variants = [
        [candidates[0], candidates[2], candidates[1]],
        [*candidates, candidates[1], (0.1, 0.45, 3, 1)],
        [(x, y, importance, 1 - changing) for x, y, importance, changing in candidates],
    ]
    for variant in variants:
        actual = ranked_supervision(model, distribution, variant)
        torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
        torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
    assert actual[2]["candidate_cell_collisions"] == 0


def test_nearby_co_cell_targets_keep_mass_and_a_valid_coordinate_mode():
    model = GazePredictor(GazePredictorConfig(feature_dim=8, dim=16, heads=2))
    mu = torch.tensor([[-0.9, 0.0]], requires_grad=True)
    distribution = PositionDistribution(
        torch.zeros(1),
        mu,
        torch.full((1, 2), math.log(0.2)),
        torch.zeros(1, 2),
        torch.ones(1, 2),
    )
    candidates = [(0.25, 0.5, 5, 0), (0.75, 0.5, 5, 0)]
    routing, coordinate, stats = ranked_supervision(model, distribution, candidates)
    actions = [model.action_at(candidate[:2], distribution) for candidate in candidates]
    mean_nll = -torch.stack([model.log_prob(distribution, action) for action in actions]).mean()
    set_gradient = torch.autograd.grad(coordinate, mu, retain_graph=True)[0]
    mean_gradient = torch.autograd.grad(mean_nll, mu)[0]
    # An expected point NLL pulls the latent to the unsupported midpoint. Set likelihood
    # instead moves this prediction toward the nearby valid point at x=0.25.
    assert set_gradient[0, 0] > 0 > mean_gradient[0, 0]
    assert coordinate < mean_nll and routing == 0
    next_point = (mu - 0.01 * set_gradient).sigmoid()[0, 0]
    assert abs(float(next_point.detach()) - 0.25) < abs(float(mu.detach().sigmoid()[0, 0]) - 0.25)
    assert stats["candidate_cell_collisions"] == 1
    assert stats["candidate_unique"] == 2 and stats["candidate_target_cells"] == 1


def test_coordinate_set_likelihood_is_invariant_to_source_box_scale():
    model, _, distribution = cells()
    candidates = [(0.1, 0.45, 5, 0), (0.4, 0.46, 4, 1), (0.42, 0.47, 3, 0)]
    routing, coordinate, _ = ranked_supervision(model, distribution, candidates)
    scale = 0.5
    scaled = PositionDistribution(
        distribution.cell_log_probs,
        distribution.mu,
        distribution.log_sigma,
        distribution.lower * scale,
        distribution.width * scale,
    )
    transformed = [(x * scale, y * scale, rank, changing) for x, y, rank, changing in candidates]
    scaled_routing, scaled_coordinate, _ = ranked_supervision(model, scaled, transformed)
    torch.testing.assert_close(scaled_routing, routing, atol=0, rtol=0)
    torch.testing.assert_close(scaled_coordinate, coordinate)


def test_coordinate_target_near_boundary_gets_no_jacobian_preference():
    model = GazePredictor(GazePredictorConfig(feature_dim=8, dim=16, heads=2))
    mu = torch.tensor([[4.0, 0.0]], requires_grad=True)
    distribution = PositionDistribution(
        torch.zeros(1), mu, torch.zeros(1, 2), torch.zeros(1, 2), torch.ones(1, 2)
    )
    candidates = [(0.5, 0.5, 5, 0), (1 / (1 + math.exp(-8)), 0.5, 4, 0)]
    _, coordinate, _ = ranked_supervision(model, distribution, candidates)
    gradient = torch.autograd.grad(coordinate, mu, retain_graph=True)[0]
    # Both points are equally far from the predicted latent. The declared higher
    # rank at the center should determine the direction, not the boundary Jacobian.
    assert gradient[0, 0] > 0
    values, weights = ranked_candidates(candidates)
    source_log_density = torch.stack(
        [
            model.log_prob(distribution, model.action_at(candidate[:2], distribution))
            for candidate in values
        ]
    )
    source_set_loss = -torch.logsumexp(weights.log().to(source_log_density) + source_log_density, 0)
    source_gradient = torch.autograd.grad(source_set_loss, mu)[0]
    assert source_gradient[0, 0] < 0


def test_the_gaussian_routing_target_is_each_patch_boxs_share_of_the_label_gaussian():
    loop = predictor()
    model = loop.predictor

    def read(gaze, fovea):
        observation = loop.encoder.encode(frames(1)[0], torch.tensor(gaze), fovea)
        state = model.initial_state(torch.tensor(gaze))
        out, _, _ = model(observation, state, dt=0.0, horizon=0.3, elapsed=0.0)
        return model.position_distribution(out)

    uniform_read, fovea_read = read((0.5, 0.5), False), read((0.3, 0.3), True)
    xy = torch.tensor((0.37, 0.61), dtype=torch.float64)
    target = routing_target(model, (0.37, 0.61), 1.0, uniform_read)
    lower, width = uniform_read.lower.detach().double(), uniform_read.width.detach().double()
    spread = 1.0 / model.config.routing

    def cdf(v):
        return 0.5 * (1 + torch.erf(v / math.sqrt(2)))

    mass = (cdf((lower + width - xy) / spread) - cdf((lower - xy) / spread)).prod(-1)
    torch.testing.assert_close(target, (mass / mass.sum()).float())
    assert int(target.argmax()) == model.cell_of((0.37, 0.61), uniform_read)  # equal boxes
    fine = model.cell_of((0.3, 0.3), fovea_read)
    centre = (fovea_read.lower[fine] + fovea_read.width[fine] / 2).tolist()
    sharp = routing_target(model, tuple(centre), 0.05, fovea_read)
    assert int(sharp.argmax()) == fine and float(sharp.sum()) == pytest.approx(1.0)
    cell = routing_target(model, (0.37, 0.61), 1.0, fovea_read, "cell")
    assert int(cell.argmax()) == model.cell_of((0.37, 0.61), fovea_read)
    assert float(cell.sum()) == 1.0 and int((cell > 0).sum()) == 1
    with pytest.raises(ValueError, match="kind"):
        routing_target(model, (0.5, 0.5), 1.0, fovea_read, "box")


def test_candidates_load_by_decision_frame_and_mirror(tmp_path):
    path = tmp_path / "candidates.jsonl"
    video = ("source", "x")
    row = dict(video=video, frames={"2": [[0.2, 0.3, 5, 0], [0.8, 0.6, 4, 1]]})
    path.write_text(json.dumps(row) + "\n")
    result = load_candidates(path, [dict(video=video)])
    mirrored = mirror_candidates(result[video])
    assert mirrored[2][0][:2] == (0.8, 0.3) and mirrored[2][1][1:] == (0.6, 4.0, 1.0)
    assert len(result[video][2]) == 2


def test_c1_training_under_ranked_ior_has_finite_nonzero_gradients():
    loop = predictor()
    clip = pair_clip_drop_tail(Clip(frames(6), list(STAMPS), list(NUMBERS), []))
    labels = {18: GazeLabel(0.2, 0.3), 36: GazeLabel(0.7, 0.6)}
    loss, metrics = pair_episode(
        loop,
        clip,
        labels,
        teacher_forcing=0.5,
        generator=torch.Generator().manual_seed(0),
        rollout_mode="ranked_ior",
    )
    loss.backward()
    assert torch.isfinite(loss) and {"c1_routing_ce", "ior_switches"} <= set(metrics)
    assert loop.predictor.routing_head.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("forcing", [0.0, 1.0])
def test_teacher_forcing_executes_the_labelled_point_by_its_chance(forcing):
    model = predictor()
    clip = pair_clip_drop_tail(
        Clip(frames(6), list(STAMPS), list(NUMBERS), [])
    )  # pairs at 0, 18, 36
    labels = {18: GazeLabel(0.2, 0.3), 36: GazeLabel(0.7, 0.6)}
    executed = []
    original = model.encoder.encode

    def encode(frame, fixation, fovea):
        executed.append(fixation.tolist())
        return original(frame, fixation, fovea)

    model.encoder.encode = encode
    loss, metrics = pair_episode(
        model, clip, labels, teacher_forcing=forcing, generator=torch.Generator().manual_seed(0)
    )
    loss.backward()
    assert metrics["position_labelled"] == 2 and metrics["decisions"] == 2
    assert metrics["forced"] == (2 if forcing else 0)
    if forcing:
        assert executed[1:] == [pytest.approx([0.2, 0.3]), pytest.approx([0.7, 0.6])]
    assert model.predictor.routing_head.weight.grad.abs().sum() > 0


def test_missing_pair_target_masks_loss_but_advances_real_history():
    model = warp_predictor()
    clip = pair_clip_drop_tail(Clip(frames(6), list(STAMPS), list(NUMBERS), []))
    labels = {36: GazeLabel(0.7, 0.6)}
    observed = []
    encode = model.encoder.encode

    def record(frame, fixation, fovea):
        observed.append((fixation.tolist(), fovea))
        return encode(frame, fixation, fovea)

    model.encoder.encode = record
    generator = torch.Generator().manual_seed(17)
    loss, metrics = pair_episode(
        model,
        clip,
        labels,
        teacher_forcing=1.0,
        generator=generator,
        rollout_mode="ranked_ior",
    )
    loss.backward()
    assert metrics["position_labelled"] == 1
    assert metrics["decisions"] == 2 and metrics["forced"] == 1
    assert len(observed) == 3 and all(read for _, read in observed)
    assert observed[-1][0] == pytest.approx([0.7, 0.6])
    reference = torch.Generator().manual_seed(17)
    torch.rand((), generator=reference)
    torch.rand((), generator=reference)
    assert torch.equal(generator.get_state(), reference.get_state())


@pytest.fixture
def episode():
    clip = pair_clip_drop_tail(Clip(frames(6), list(STAMPS), list(NUMBERS), []))
    points = ((0.2, 0.3, 5, 0), (0.7, 0.6, 4, 1), (0.4, 0.8, 3, 0))
    labels = {18: GazeLabel(0.2, 0.3), 36: GazeLabel(0.2, 0.3)}
    candidates = dict.fromkeys(labels, points)
    return clip, labels, candidates


def observed_predictor():
    base = predictor()
    model = AcquisitionLoop(
        base.predictor, base.encoder, nominal_dt=0.6, initial_read="centre_warp"
    )
    original_encode, original_decide = model.encoder.encode, model.predictor.decide
    reads, actions = [], []

    def encode(frame, fixation, fovea):
        reads.append((fixation.clone(), fovea))
        return original_encode(frame, fixation, fovea)

    def decide(*args, **kwargs):
        action = original_decide(*args, **kwargs)
        actions.append(dict(target=kwargs.get("target"), action=action))
        return action

    model.encoder.encode = encode
    model.predictor.decide = decide
    return model, reads, actions


@pytest.mark.parametrize("forcing", [0.0, 1.0])
def test_ranked_episode_executes_greedy_or_valid_forced_candidates_with_finite_gradients(
    episode, forcing
):
    clip, labels, candidates = episode
    model, reads, actions = observed_predictor()
    loss, metrics = pair_episode(
        model,
        clip,
        labels,
        teacher_forcing=forcing,
        generator=torch.Generator().manual_seed(47),
        candidates=candidates,
        routing="cell",
    )
    loss.backward()
    assert metrics["forced"] == int(forcing * 2)
    assert metrics["free_decisions"] == int((1 - forcing) * 2)
    assert metrics["teacher_forcing_probability"] == forcing
    assert all(fovea for _, fovea in reads)
    assert "ior_switches" not in metrics
    assert "coordinate_latent_set_nll" in metrics
    assert metrics["candidate_total"] == metrics["candidate_unique"] == 3
    assert metrics["candidate_c1_mass"] == pytest.approx(6 / 11)
    assert torch.isfinite(loss)
    for parameter in model.predictor.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
    assert model.predictor.routing_head.weight.grad.abs().sum() > 0
    for index, action in enumerate(actions):
        torch.testing.assert_close(reads[index + 1][0], action["action"].fixation)
        if forcing:
            assert tuple(action["target"]) in {point[:2] for point in candidates[18]}
        else:
            assert action["target"] is None


def test_teacher_forcing_samples_alternatives_instead_of_always_replaying_c1(episode):
    clip, labels, candidates = episode
    seen = set()
    with torch.no_grad():
        for seed in range(16):
            model, _, actions = observed_predictor()
            _, metrics = pair_episode(
                model,
                clip,
                labels,
                teacher_forcing=1.0,
                generator=torch.Generator().manual_seed(seed),
                candidates=candidates,
                routing="cell",
            )
            assert metrics["forced"] == 2
            seen.update(tuple(action["target"]) for action in actions)
    assert seen == {candidate[:2] for candidate in candidates[18]}


def ranked_config(**changes):
    values = dict(
        manifest="manifest.json",
        weights="weights",
        candidates="candidates.jsonl",
        episode_frames=16,
        initial_read="centre_warp",
        candidate_objective="ranked_set",
        sft_routing_target="cell",
        rollout_mode="greedy",
        steps=10000,
        pair_teacher_forcing=0.5,
        pair_teacher_forcing_final=0.0,
        pair_teacher_forcing_decay_steps=5000,
    )
    return PredictorConfig(**dict(values, **changes))


def test_scheduled_episode_is_identical_after_config_reload_and_same_global_sample_seed(
    episode, tmp_path
):
    clip, labels, candidates = episode
    original = ranked_config()
    config_path = tmp_path / "config.json"
    atomic_json(asdict(original), config_path)
    resumed = load_config(PredictorConfig, config_path)
    step, position, video = 2500, 40007, ("source", "same_video")
    seed = seeded(original.seed, position, video)
    generator_seed = seeded(seed, "pair_teacher_forcing")
    results, models, generators = [], [], []
    for config in (original, resumed):
        model, reads, actions = observed_predictor()
        generator = torch.Generator().manual_seed(generator_seed)
        metrics = fit_episode(
            model,
            clip,
            labels,
            config,
            scale=1,
            generator=generator,
            candidates=candidates,
            step=step,
        )
        results.append(metrics)
        models.append((model, reads, actions))
        generators.append(generator)
    assert results[0] == results[1]
    assert results[0]["teacher_forcing_probability"] == 0.25
    assert torch.equal(generators[0].get_state(), generators[1].get_state())
    for left, right in zip(models[0][1], models[1][1], strict=True):
        assert torch.equal(left[0], right[0]) and left[1] == right[1]
    for left, right in zip(
        models[0][0].predictor.parameters(), models[1][0].predictor.parameters(), strict=True
    ):
        if left.grad is None:
            assert right.grad is None
        else:
            assert torch.equal(left.grad, right.grad)
