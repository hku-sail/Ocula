"""Exact closed-loop composition and fair common-runtime scope on tiny Qwen."""

import json
from copy import copy

import torch

from ocula.data.mcq import answer_token_ids
from ocula.rollout import AcquisitionLoop
from ocula.runtime import sensor
from ocula.runtime.fast import fast_runtime
from tests.fakes import pairs, same


def test_composition_preserves_actions_features_and_reader_logits(
    tiny_stack, tiny_predictor, cpu_graphs
):
    _, reader = tiny_stack
    loop = tiny_predictor
    images, stamps = pairs(3, 64, 96, seed=72), [0.0, 0.3, 0.6]
    answers = answer_token_ids(reader.tokenizer, ("A", "B"))
    with torch.no_grad():
        before = loop.rollout(images, stamps, mode="greedy")
        logits_before = reader.option_logits(before.observations, stamps, "What happens?", answers)
        with fast_runtime([loop]) as runtime:
            optimized = runtime.policy(loop)
            assert optimized is not loop
            assert optimized.predictor.predictor is loop.predictor
            assert optimized.encoder.encoder is loop.encoder
            assert runtime.sensor.raster_plan is sensor.raster_plan
            after = optimized.rollout(images, stamps, mode="greedy")
            logits_after = reader.option_logits(
                after.observations, stamps, "What happens?", answers
            )
            json.dumps({"identity": runtime.identity(), "stats": runtime.stats})
    same(before, after)
    assert torch.equal(logits_before, logits_after)


def test_policies_are_deduplicated_and_a_baseline_panel_needs_none(tiny_predictor, cpu_graphs):
    loop = tiny_predictor
    uniform = copy(loop.encoder)
    second = AcquisitionLoop(loop.predictor, uniform, nominal_dt=0.3).eval()
    with torch.no_grad(), fast_runtime([loop, second, loop]) as runtime:
        assert runtime.stats["policies"] == 2
        assert runtime.policy(loop) is not runtime.policy(second)
        assert runtime.policy(second).encoder.encoder is uniform
    with torch.no_grad(), fast_runtime([]) as runtime:
        assert runtime.stats["policies"] == 0
