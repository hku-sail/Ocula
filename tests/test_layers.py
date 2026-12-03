"""A frozen copy of the predictor (as rollouts use it) must compute exactly what the trainable one does."""

from copy import deepcopy
from dataclasses import replace
from typing import cast

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from ocula.models.layers import PredictorAttention
from ocula.models.predictor import GazePredictor, GazePredictorConfig
from ocula.models.qwen3 import FoveatedEncoder
from ocula.rollout import AcquisitionLoop
from tests.fakes import FakeEncoder, frames


@pytest.mark.parametrize("alias", ["cross", "memory", "self"])
@pytest.mark.parametrize("strided", [False, True])
def test_real_width_attention_matches_frozen_reference_and_gradient_forward(alias, strided):
    """PredictorAttention matches a frozen copy exactly and nn.MultiheadAttention up to rounding,
    on contiguous and strided inputs, for packed KV, separate QKV and packed QKV projections."""
    torch.manual_seed(9)
    standard = nn.MultiheadAttention(384, 8, batch_first=True).eval()
    live = PredictorAttention(384, 8).eval()
    live.load_state_dict(standard.state_dict(), strict=True)  # the same parameter names
    reference = deepcopy(live).requires_grad_(False)
    query = torch.randn(8, 4 if strided else 2, 384)
    context = torch.randn(8, 8 if strided else 4, 384)
    if strided:
        query, context = query[:, ::2], context[:, ::2]
        assert not query.is_contiguous() and not context.is_contiguous()
    if alias == "cross":
        key, value = context, context
    elif alias == "memory":
        key, value = query, query + 0.2
    else:
        key = value = query

    with torch.no_grad():
        expected = live(query, key, value, need_weights=False)[0]
        anchor = reference(query, key, value, need_weights=False)[0]
        torch.testing.assert_close(expected, anchor, rtol=0, atol=0)
        torch.testing.assert_close(expected, standard(query, key, value, need_weights=False)[0])
    replay = live(query, key, value, need_weights=False)[0]
    torch.testing.assert_close(replay, expected, rtol=0, atol=0)
    replay.square().mean().backward()
    assert live.in_proj_weight.grad is not None
    assert torch.isfinite(live.in_proj_weight.grad).all()
    assert live.in_proj_weight.grad.abs().max() > 0
    assert all(
        not parameter.requires_grad and parameter.grad is None
        for parameter in reference.parameters()
    )


def test_attention_projections_always_receive_contiguous_sequence_first_inputs(monkeypatch):
    """Guard the layout that removes requires_grad-dependent matmul dispatch."""
    seen = []
    original = F.linear

    def record_linear(value, weight, bias=None):
        seen.append((value.ndim, value.is_contiguous(), weight.requires_grad))
        return original(value, weight, bias)

    monkeypatch.setattr(F, "linear", record_linear)
    live = PredictorAttention(384, 8).eval()
    reference = deepcopy(live).requires_grad_(False)
    query, context = torch.randn(8, 2, 384)[:, ::2], torch.randn(8, 8, 384)[:, ::2]
    with torch.no_grad():
        live(query, context, context, need_weights=False)
        reference(query, context, context, need_weights=False)
    projections = [record for record in seen if record[0] == 3]
    assert len(projections) == 4  # Q and packed KV, once per predictor
    assert all(contiguous for _, contiguous, _ in projections)
    assert {requires_grad for _, _, requires_grad in projections} == {False, True}


class WideFakeEncoder(FakeEncoder):
    """Real sensor geometry with the production feature dimension."""

    def __init__(self):
        super().__init__(pixels=8192, radius=0.2)
        generator = torch.Generator().manual_seed(9)
        self.deep_projection = torch.randn(8, 2304, generator=generator)

    def encode(self, *args):
        observation = super().encode(*args)
        deep = observation.deep @ self.deep_projection
        return replace(observation, deep=deep, features=deep.mean(1))


def test_a_production_shape_frozen_copy_rolls_out_exactly_as_the_live_predictor():
    torch.manual_seed(47)
    config = GazePredictorConfig(
        feature_dim=2304, dim=384, heads=8, memory_slots=4, memory_blocks=2, action_blocks=3
    )
    live = GazePredictor(config).eval()
    # Zero-init residuals and heads would hide a rounding difference in the trunk.
    with torch.no_grad():
        for layer in (live.routing_head, live.sigma_head):
            nn.init.normal_(layer.weight, std=0.03)
            nn.init.normal_(layer.bias, std=0.03)
    reference = deepcopy(live).requires_grad_(False)
    encoder = cast(FoveatedEncoder, WideFakeEncoder())
    owner = AcquisitionLoop(live, encoder, nominal_dt=0.3)
    anchor = AcquisitionLoop(reference, encoder, nominal_dt=0.3)
    video = frames(6)
    stamps = [i * 0.3 for i in range(len(video))]
    with torch.no_grad():
        path = owner.rollout(video, stamps, mode="greedy")
        other = anchor.rollout(video, stamps, mode="greedy")
    assert [step.fixation for step in path.steps] == [step.fixation for step in other.steps]
    for original, frozen in zip(path.distributions, other.distributions, strict=True):
        for left, right in zip(
            (original.cell_log_probs, original.mu, original.log_sigma),
            (frozen.cell_log_probs, frozen.mu, frozen.log_sigma),
            strict=True,
        ):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
