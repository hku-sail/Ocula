"""The recurrent gaze predictor: retina cells, latent coordinates, exact densities and its decisions."""

import math
from typing import cast

import pytest
import torch

from ocula.models.predictor import (
    Action,
    GazePredictorConfig,
    PositionDistribution,
    covering,
)
from ocula.models.qwen3 import FoveatedEncoder
from ocula.rollout import AcquisitionLoop
from tests.fakes import FakeEncoder, frames, gaze_predictor

STAMPS = [0.0, 0.3, 0.6, 0.9]
POINTS = [(0.3, 0.6), (0.7, 0.35), (0.3, 0.6)]
GAZE = (0.62, 0.3)


def perturb(model, seed=11):
    """Move every parameter by seeded noise, as training would."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.05)


def read_at(model, gaze=GAZE, fovea=True):
    """The readout, initial state and observation after one frame read at `gaze`."""
    state = model.initial_state(torch.tensor(gaze))
    observation = FakeEncoder().encode(frames(1)[0], torch.tensor(gaze), fovea)
    out, memory, visits = model(observation, state, dt=0.0, horizon=0.3, elapsed=0.0)
    return out, state, observation, memory, visits


def rollout(model, **kwargs):
    """Decided fovea reads after a uniform first frame."""
    loop = AcquisitionLoop(model, cast(FoveatedEncoder, FakeEncoder()), nominal_dt=0.3)
    return loop.rollout(frames(), STAMPS, **kwargs)


def inside(point, distribution, cell):
    """Whether `point` lies in the box of `cell`."""
    point = torch.as_tensor(point, dtype=distribution.lower.dtype)
    low, size = distribution.lower[cell], distribution.width[cell]
    return bool((low - 1e-6 <= point).all() and (point <= low + size + 1e-6).all())


def test_cells_are_the_patches_just_read():
    model = gaze_predictor()
    out, _, observation, *_ = read_at(model)
    distribution = model.position_distribution(out)
    height, frame_width = observation.layout.size_hw
    boxes = torch.tensor(observation.layout.patch_boxes()).float()
    boxes /= torch.tensor([frame_width, height, frame_width, height])
    assert len(distribution.cell_log_probs) == observation.layout.patches
    torch.testing.assert_close(
        torch.cat([distribution.lower, distribution.lower + distribution.width], -1), boxes
    )
    own = model.cell_of(GAZE, distribution)
    assert inside(GAZE, distribution, own)
    area = distribution.width.prod(-1)
    assert float(area[own]) < float(area.median())  # finest at the gaze


def test_on_a_tiling_read_the_density_integrates_to_one():
    model = gaze_predictor()
    out, _, _observation, *_ = read_at(model, fovea=False)  # the uniform lattice tiles the frame
    distribution = model.position_distribution(out)
    lower, width = distribution.lower.double(), distribution.width.double()
    assert float(width.prod(-1).sum()) == pytest.approx(1.0)
    generator = torch.Generator().manual_seed(5)
    count = len(lower)
    distribution = PositionDistribution(
        distribution.cell_log_probs.detach().double(),
        0.5 * torch.randn(count, 2, generator=generator, dtype=torch.float64),
        0.2 * torch.randn(count, 2, generator=generator, dtype=torch.float64),
        lower,
        width,
    )
    for point in torch.rand(200, 2, generator=generator, dtype=torch.float64):
        assert inside(point, distribution, model.cell_of(point, distribution))
    grid = (torch.arange(200, dtype=torch.float64) + 0.5) / 200
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    points = torch.stack([xx.flatten(), yy.flatten()], -1)
    index = covering(points, lower + width / 2, width)
    latent = torch.logit((points - lower[index]) / width[index])
    density = torch.stack(
        [
            model.log_prob(distribution, Action(p, int(c), z)).exp()
            for p, c, z in zip(points, index, latent, strict=True)
        ]
    )
    assert float(density.mean()) == pytest.approx(1.0, rel=0.01)


def test_the_initial_policy_is_neutral_and_keeps_the_gaze_in_its_own_patch():
    model = gaze_predictor()
    out, _, observation, *_ = read_at(model)
    distribution = model.position_distribution(out)
    count = observation.layout.patches
    assert torch.allclose(distribution.cell_log_probs.exp(), torch.full((count,), 1 / count))
    assert torch.allclose(distribution.log_sigma, torch.zeros(count, 2), atol=1e-6)  # sigma_init 1
    lower, width = distribution.lower, distribution.width
    median = lower + width * torch.sigmoid(distribution.mu)
    own = model.cell_of(GAZE, distribution)
    torch.testing.assert_close(median[own], torch.tensor(GAZE), atol=1e-6, rtol=0)
    height, frame_width = observation.layout.size_hw
    pixel = torch.tensor([1 / frame_width, 1 / height])  # each patch's point nearest the gaze
    nearest = torch.minimum(torch.maximum(torch.tensor(GAZE), lower + pixel), lower + width - pixel)
    torch.testing.assert_close(median, nearest, atol=1e-5, rtol=0)
    perturb(model)  # trained: each patch's mean moves from there by its own residual
    out, *_ = read_at(model)
    assert out["delta"].abs().min() > 0
    torch.testing.assert_close(model.position_distribution(out).mu, out["base"] + out["delta"])


def test_greedy_reads_the_most_probable_cell_at_its_median():
    model = gaze_predictor()
    with torch.no_grad():
        model.routing_head.weight.normal_(std=0.5)
    out, state, *_ = read_at(model)
    distribution = model.position_distribution(out)
    greedy = model.decide(out, state)
    assert greedy.cell == int(distribution.cell_log_probs.argmax())
    assert greedy.latent is not None
    assert torch.allclose(greedy.latent, distribution.mu[greedy.cell].float())


def test_a_forced_point_is_read_in_the_cell_containing_it():
    model = gaze_predictor()
    out, state, *_ = read_at(model)
    distribution = model.position_distribution(out)
    own = model.decide(out, state, target=GAZE)
    assert own.cell == model.cell_of(GAZE, distribution)
    assert torch.equal(own.fixation, torch.tensor(GAZE))
    assert math.isfinite(float(model.log_prob(distribution, own).detach()))
    corner = model.decide(out, state, target=(1.0, 0.0))  # a frame corner: held just inside
    assert corner.latent is not None and torch.isfinite(corner.latent).all()
    assert corner.cell == model.action_at((1.0, 0.0), distribution).cell


def test_the_localization_branch_reads_every_patch_at_its_source_geometry():
    model = gaze_predictor()
    with torch.no_grad():
        model.routing_head.weight.normal_()
    out, *_ = read_at(model)
    model.position_distribution(out).mu.sum().backward()
    for name in ("patch_deep", "patch_position", "patch_extent", "patch_relative"):
        grads = [p.grad for p in getattr(model, name).parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads), name


def test_each_cell_sees_tokens_and_patches_through_a_window_around_it():
    model = gaze_predictor()
    observation = FakeEncoder().encode(frames(1)[0], torch.tensor(GAZE), True)
    tokens = observation.xy
    boxes = model._boxes(observation)
    centres, sizes = (boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]
    windows = model._windows(tokens, centres, 5, centres, sizes)
    blocks, heads = model.locality.shape
    assert windows.shape == (blocks, heads, len(centres), len(tokens) + 5 + len(centres))
    assert windows[..., len(tokens) : len(tokens) + 5].abs().max() == 0  # context and memory
    patches = windows[0, 0, :, len(tokens) + 5 :]  # the narrowest head
    assert torch.equal(patches.diagonal(), torch.zeros(len(centres)))  # each cell's own patch
    assert (patches <= 0).all()
    assert model.locality[0, 0] < model.locality[0, -1]  # from local to frame-wide


def test_advance_records_the_executed_point_the_read_and_the_displacement():
    model = gaze_predictor()
    out, state, _, memory, visits = read_at(model)
    uniform = Action(state.fixation.clone(), fovea=False)
    for action, fovea, added in ((uniform, False, 0.0), (model.decide(out, state), True, 1.0)):
        after = model.advance(state, action, memory, visits)
        assert torch.equal(after.fixation, action.fixation)
        assert float(after.visits.sum()) == pytest.approx(float(visits.sum()) + added)
        assert float(after.last_action[2]) == float(fovea)
        moved = float((action.fixation - state.fixation).norm())
        assert float(after.last_action[3]) == pytest.approx(moved)


def test_activation_checkpointing_does_not_change_outputs():
    model = gaze_predictor()
    with torch.no_grad():
        plain, *_ = read_at(model)
    with torch.enable_grad():
        checkpointed, *_ = read_at(model)
    for key in ("routing", "delta", "raw_sigma", "base"):
        assert torch.allclose(plain[key], checkpointed[key], atol=1e-6)


@pytest.mark.parametrize(
    "settings",
    [
        dict(routing=0),
        dict(sigma_init=5.0),
        dict(sigma_min=0.0),
        dict(dim=30, heads=8),
        dict(ffn_mult=0),
        dict(ffn_mult=1.5),
    ],
)
def test_config_rejects_invalid_settings(settings):
    with pytest.raises(ValueError):
        GazePredictorConfig(**settings)


def test_a_stream_of_reads_trains_every_parameter():
    model = gaze_predictor()
    perturb(model)
    state = model.initial_state(torch.tensor([0.5, 0.5]))
    encoder = FakeEncoder()
    losses = []
    for t, frame in enumerate(frames()):
        observation = encoder.encode(frame, state.fixation, t > 0)
        out, memory, visits = model(
            observation,
            state,
            dt=0.3 if t else 0.0,
            horizon=0.3,
            elapsed=t * 0.3,
            readout=t < 3,
        )
        assert memory.shape == (model.config.memory_slots, model.config.dim)
        assert memory.requires_grad and torch.isfinite(memory).all()
        if t == 3:
            assert out is None
            losses.append(memory.square().mean())
            break
        assert out is not None
        distribution = model.position_distribution(out)
        boxes = model._boxes(observation)
        torch.testing.assert_close(distribution.lower, boxes[:, :2])
        torch.testing.assert_close(distribution.width, boxes[:, 2:] - boxes[:, :2])
        assert len(distribution.mu) == observation.layout.patches
        action = model.action_at(POINTS[t], distribution)
        losses.append(-model.log_prob(distribution, action))
        state = model.advance(state, action, memory, visits)
        assert torch.equal(state.fixation, action.fixation)
    torch.stack(losses).sum().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name


def test_greedy_stays_in_its_patch_or_moves_to_a_far_patch_whose_logit_dominates():
    model = gaze_predictor()
    out, state, *_ = read_at(model)
    distribution = model.position_distribution(out)
    own, far = model.cell_of(GAZE, distribution), model.cell_of((0.05, 0.95), distribution)

    def greedy(cell):
        routing = out["routing"].detach().index_fill(0, torch.tensor([cell]), 5.0)
        return model.decide(dict(out, routing=routing), state)

    stay, jump = greedy(own), greedy(far)
    assert stay.cell == own and torch.allclose(stay.fixation, torch.tensor(GAZE), atol=1e-6)
    assert jump.cell == far and inside(jump.fixation, distribution, far)
    assert float((jump.fixation - torch.tensor(GAZE)).norm()) > 0.3


def test_a_rollout_reads_inside_its_patches():
    model = gaze_predictor()
    perturb(model)
    with torch.no_grad():
        path = rollout(model)
    for action, distribution in zip(path.actions, path.distributions, strict=True):
        assert inside(action.fixation, distribution, action.cell)
    assert path.encoder_calls == len(STAMPS) and not path.steps[0].fovea


def test_a_greedy_rollout_reads_the_most_probable_patch_just_read_at_its_median():
    model = gaze_predictor()
    with torch.no_grad():
        model.routing_head.weight.normal_(std=0.5)
        path = rollout(model, mode="greedy")
    for t, action in enumerate(path.actions):
        distribution, cell = path.distributions[t], action.cell
        assert len(distribution.lower) == path.observations[t].layout.patches
        assert cell == int(distribution.cell_log_probs.argmax())
        median = distribution.lower[cell] + distribution.width[cell] * torch.sigmoid(
            distribution.mu[cell]
        )
        torch.testing.assert_close(action.fixation, median)
        assert path.observations[t + 1].layout.gaze == pytest.approx(action.fixation.tolist())
