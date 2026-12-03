"""The native Qwen boundary of the fast runtime entry, sensor, predictor and Reader, with
real tiny CPU models and an explicit graph stub."""

from contextlib import contextmanager
from copy import deepcopy

import pytest
import torch

from ocula.data.acquisition import Clip
from ocula.data.mcq import answer_token_ids
from ocula.models.geometry import SensorConfig
from ocula.models.predictor import GazePredictor, GazePredictorConfig
from ocula.rollout import AcquisitionLoop
from ocula.runtime import sensor
from scripts import evaluate as eval_mod
from tests.fakes import evaluator_reads, frames, same

pytestmark = pytest.mark.usefixtures("cpu_graphs")


def native_methods(encoder, reader):
    """Include every nested vision/language forward, not just their top levels."""
    methods = {}
    for root_name, root in (("model", encoder.model), ("tower", encoder.tower)):
        for name, module in root.named_modules():
            methods[f"{root_name}.{name}.forward"] = module.forward
    for name in ("geometry", "positions", "rotary", "forward"):
        methods[f"tower.{name}"] = getattr(encoder.tower, name)
    methods["encoder.encode_frames"] = encoder.encode_frames
    for name in dir(type(reader)):
        if not name.startswith("__") and callable(getattr(type(reader), name)):
            methods[f"reader.{name}"] = getattr(reader, name)
    return methods


def assert_native_methods(expected, encoder, reader):
    actual = native_methods(encoder, reader)
    assert actual.keys() == expected.keys()
    for name, original in expected.items():
        current = actual[name]
        assert getattr(current, "__self__", None) is getattr(original, "__self__", None), name
        assert getattr(current, "__func__", current) is getattr(original, "__func__", original), (
            name
        )


def test_native_tree_short_rollout_actions_terminal_and_raw_logits(tiny_stack):
    loop, reader, images, stamps = make_predictor(tiny_stack)
    encoder = loop.encoder
    images, stamps = images[:3], stamps[:3]
    reads = evaluator_reads(loop)
    uniform = reads["uniform"][0]
    original = native_methods(encoder, reader)
    uniform_methods = (uniform.encode, uniform.encode_frames)
    answer_ids = answer_token_ids(reader.tokenizer, ("A", "B"))
    queries = [("What happens?", answer_ids), ("What is visible?", answer_ids)]
    absorb = []
    hook = loop.predictor.register_forward_hook(
        lambda _module, _args, kwargs, _output: absorb.append(kwargs["readout"]),
        with_kwargs=True,
    )
    owners = (loop, loop.predictor, encoder, uniform, encoder.tower)
    dictionaries = [(owner, dict(owner.__dict__)) for owner in owners]
    try:
        with torch.no_grad():
            with predictor_trace(loop.predictor) as before_trace:
                before = loop.rollout(images, stamps, mode="greedy")
            before_logits = reader.answer(before.observations, stamps, queries)
            assert absorb == [True, True, False]
            absorb.clear()
            plans = []

            def planner(layout, device):
                plans.append(layout)
                return execution.raster_plan(layout, device)

            # memoized inside the execution with its planner, as score_manifest does
            with (
                eval_mod.inference_execution("fast", reads) as execution,
                eval_mod.memoize_geometry(planner),
            ):
                assert execution.raster_plan is sensor.raster_plan
                optimized = execution.encoders["gaze"][2].policy
                with predictor_trace(optimized.predictor) as after_trace:
                    after = optimized.rollout(images, stamps, mode="greedy")
                after_logits = reader.answer(after.observations, stamps, queries)
                assert absorb == [True, True, False]
            same(before, after)
            same(before_trace, after_trace)
            same(before_logits, after_logits)
        assert plans
        assert before.encoder_calls == after.encoder_calls == len(images)
        assert before.steps[-1].action is after.steps[-1].action is None
        assert_native_methods(original, encoder, reader)
        assert (uniform.encode, uniform.encode_frames) == uniform_methods
        for owner, before_dict in dictionaries:
            assert owner.__dict__ == before_dict
    finally:
        hook.remove()


def test_official_singleton_retains_no_predictor_path_and_reader_results(tiny_stack):
    """A clip of one observation reads through the official encode_frames(taps=False) path,
    without a predictor step."""
    loop, reader, images, stamps = make_predictor(tiny_stack)
    encoder = loop.encoder
    reads = evaluator_reads(loop)
    original = native_methods(encoder, reader)
    records = [
        {
            "question_uid": "native-boundary-one",
            "question": "What is visible?",
            "options": ["A. A scene", "B. A person"],
            "answer": "A",
        }
    ]
    clip = Clip(images[:1], stamps[:1], [0], records)
    hidden = []
    hook = encoder.model.model.language_model.register_forward_hook(
        lambda _module, _args, output: hidden.append(output.last_hidden_state.detach().clone())
    )
    try:
        with torch.no_grad():
            with predictor_trace(loop.predictor) as before_trace:
                before = eval_mod.loop_scores(
                    reader, encoder, reads["gaze"][2], clip, records, encoder.sensor
                )
            before_hidden = list(hidden)
            hidden.clear()
            with (
                eval_mod.inference_execution("fast", reads) as execution,
                eval_mod.memoize_geometry(execution.raster_plan),
            ):
                run = execution.encoders["gaze"]
                with predictor_trace(run[2].policy.predictor) as after_trace:
                    after = eval_mod.loop_scores(
                        reader, run[0], run[2], clip, records, encoder.sensor
                    )
            same(before, after)
            same(before_hidden, hidden)
            assert len(hidden) == 2  # Original prefix plus one suffix; DynamicCache retained.
            ids = answer_token_ids(reader.tokenizer, ("A", "B"))
            same(reader._head(before_hidden[-1][0, -1], ids), reader._head(hidden[-1][0, -1], ids))
        assert before_trace == after_trace == {"forward": [], "decide": [], "advance": []}
        assert len(before[0]["observation_visual_tokens"]) == 1
        assert before[0]["fovea_frames"] == 0
        assert_native_methods(original, encoder, reader)
    finally:
        hook.remove()


def make_predictor(tiny_stack):
    encoder, reader = tiny_stack
    encoder.model.eval().requires_grad_(False)
    encoder.tower.eval().requires_grad_(False)
    encoder.sensor = SensorConfig(pixels=4096, alpha=0.26, radius=0.1)
    torch.manual_seed(17)
    config = GazePredictorConfig(feature_dim=64, dim=32, heads=4, memory_slots=2)
    predictor = GazePredictor(config).eval().requires_grad_(False)
    loop = AcquisitionLoop(predictor, encoder, nominal_dt=0.3).eval()
    images = [torch.stack([image, image.flip(-1)]) for image in frames(4, height=96, width=128)]
    return loop, reader, images, [0.0, 0.3, 0.6, 0.9]


@contextmanager
def predictor_trace(predictor):
    trace, restore = {}, []
    missing = object()
    try:
        for name in ("forward", "decide", "advance"):
            original = getattr(predictor, name)
            restore.append((name, predictor.__dict__.get(name, missing)))
            trace[name] = []

            def wrapped(*args, _name=name, _original=original, **kwargs):
                value = _original(*args, **kwargs)
                trace[_name].append(deepcopy(value))
                return value

            setattr(predictor, name, wrapped)
        yield trace
    finally:
        for name, original in reversed(restore):
            if original is missing:
                delattr(predictor, name)
            else:
                setattr(predictor, name, original)
