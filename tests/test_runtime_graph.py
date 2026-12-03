"""Host-independent checks of the predictor graph runtime: the original tensor core, its
guards, and source sizes that enter as graph inputs instead of specializing a graph."""

import gc
import weakref
from dataclasses import replace

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from ocula.models.geometry import Layout, SampledLayout, SensorConfig
from ocula.models.predictor import GazePredictor, GazePredictorConfig, PredictorState
from ocula.runtime.graph import (
    GRAPH_VERSION,
    PredictorGraphRuntime,
    _Entry,
    _fingerprint,
    _host_boxes,
    _metadata,
    _predictor_core,
    _PredictorCache,
    _validate_boxes,
)
from tests.fakes import FakeEncoder, frames, gaze_predictor


def predictor_inputs(fovea=True):
    """A perturbed frozen predictor, an observation read at (0.31, 0.73) and a non-initial
    state."""
    model = gaze_predictor().requires_grad_(False)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    observation = FakeEncoder().encode(frames(1)[0], torch.tensor([0.31, 0.73]), fovea)
    state = model.initial_state(torch.tensor([0.31, 0.73]))
    state = PredictorState(state.memory + 0.17, state.visits + 0.3, state.last_action)
    return model, observation, state


def resized_observation(observation, scale):
    layout = observation.layout
    size = tuple(int(value * scale) for value in layout.size_hw)
    if isinstance(layout, SampledLayout):
        layout = replace(layout, size_hw=size, samples=layout.samples * scale)
    else:
        assert isinstance(layout, Layout)
        layout = replace(layout, size_hw=size, xs=layout.xs * scale, ys=layout.ys * scale)
    return replace(observation, layout=layout)


@pytest.mark.parametrize("fovea", [False, True])
@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("times", [(0.0, 0.3, 0.0), (0.3, 0.3, 1.2), (1.2, 1.2, 8.4)])
def test_prepared_core_matches_the_eager_forward_exactly_at_each_source_size(fovea, scale, times):
    model, observation, state = predictor_inputs(fovea=fovea)
    observation = resized_observation(observation, scale)
    dt, horizon, elapsed = times
    boxes = _host_boxes(observation)
    metadata = _metadata(model, observation, dt=dt, horizon=horizon, elapsed=elapsed)
    _validate_boxes(boxes, metadata)
    with torch.no_grad():
        before = model(observation, state, dt=dt, horizon=horizon, elapsed=elapsed)
        after = _predictor_core(model, observation, state, boxes, metadata)
    assert before[0].keys() == after[0].keys()
    for name in before[0]:
        assert torch.equal(before[0][name], after[0][name])
    for left, right in zip(before[1:], after[1:], strict=True):
        assert torch.equal(left, right)


def test_core_does_not_change_observation_or_recurrent_inputs():
    model, observation, state = predictor_inputs()
    tensors = [
        observation.features,
        observation.deep,
        observation.xy,
        observation.extent,
        state.memory,
        state.visits,
        state.last_action,
    ]
    originals = [tensor.clone() for tensor in tensors]
    boxes = _host_boxes(observation)
    metadata = _metadata(model, observation, dt=0.3, horizon=0.3, elapsed=0.6)
    with torch.no_grad():
        _predictor_core(model, observation, state, boxes, metadata)
    for original, actual in zip(originals, tensors, strict=True):
        assert torch.equal(original, actual)


def test_predictor_box_normalization_is_identical():
    model, observation, _state = predictor_inputs()
    assert torch.equal(_host_boxes(observation), model._boxes(observation))


def test_too_narrow_cells_keep_original_error():
    model, observation, _state = predictor_inputs()
    boxes = _host_boxes(observation)
    boxes[:, 2:] = boxes[:, :2] + 1e-5
    metadata = _metadata(model, observation, dt=0.3, horizon=0.3, elapsed=0.6)
    with pytest.raises(ValueError, match="narrower than two source pixels"):
        _validate_boxes(boxes, metadata)


@pytest.mark.parametrize("maximum", [0, -1, True, 1.5])
def test_invalid_cache_size_is_rejected(maximum):
    with pytest.raises(ValueError, match="positive integer"):
        PredictorGraphRuntime([], maximum)


def test_unfrozen_model_is_rejected():
    model, _, _ = predictor_inputs()
    model.requires_grad_(True)
    with pytest.raises(RuntimeError, match="frozen"):
        PredictorGraphRuntime([model])


def test_training_model_is_rejected():
    model, _, _ = predictor_inputs()
    model.train()
    with pytest.raises(RuntimeError, match="eval-mode"):
        PredictorGraphRuntime([model])


def test_cpu_predictor_is_rejected_with_clear_error():
    model, _, _ = predictor_inputs()
    with pytest.raises(RuntimeError, match="CUDA predictor"):
        PredictorGraphRuntime([model])


def test_last_observation_fallback_is_original_forward():
    model, observation, state = predictor_inputs()
    runtime = PredictorGraphRuntime([], 8)
    with torch.no_grad():
        before = model(observation, state, dt=0.3, horizon=0.3, elapsed=0.6, readout=False)
        after = runtime.forward(
            model, observation, state, dt=0.3, horizon=0.3, elapsed=0.6, readout=False
        )
    assert before[0] is after[0] is None
    for left, right in zip(before[1:], after[1:], strict=True):
        assert torch.equal(left, right)
    assert runtime.stats["eager_last_observations"] == 1


def test_flop_counter_executes_one_eager_forward():
    model, observation, state = predictor_inputs()
    runtime = PredictorGraphRuntime([], 8)
    with torch.no_grad(), FlopCounterMode(display=False):
        actual = runtime.forward(model, observation, state, dt=0.3, horizon=0.3, elapsed=0.6)
    assert actual[0] is not None
    assert runtime.stats["eager_instrumented_calls"] == 1
    assert runtime.stats["graph_captures"] == 0


def test_grad_enabled_graph_forward_is_rejected():
    model, observation, state = predictor_inputs()
    runtime = PredictorGraphRuntime([], 8)
    with torch.enable_grad(), pytest.raises(RuntimeError, match="no_grad"):
        runtime.forward(model, observation, state, dt=0.3, horizon=0.3, elapsed=0.6)


@pytest.mark.parametrize("tensor_name", ["features", "deep"])
def test_graph_key_requires_predictor_features(tensor_name):
    model, observation, state = predictor_inputs()
    runtime = PredictorGraphRuntime([], 8)
    observation = replace(observation, **{tensor_name: None})
    with pytest.raises(ValueError, match="tap features"):
        runtime._key(model, observation, state)


def test_a_later_runtime_reuses_the_predictors_graphs(monkeypatch):
    model, _, _ = predictor_inputs()
    monkeypatch.setattr(PredictorGraphRuntime, "_frozen", staticmethod(lambda _: None))
    sentinel = object()
    first = PredictorGraphRuntime([model])
    first._cache_for(model).entries[("test",)] = sentinel
    assert first.identity()["runtime"] == GRAPH_VERSION
    second = PredictorGraphRuntime([model])
    assert second._cache_for(model).entries[("test",)] is sentinel
    assert second.stats["graph_captures"] == 0


def test_parameter_mutation_invalidates_persistent_graphs(monkeypatch):
    model, _, _ = predictor_inputs()
    monkeypatch.setattr(PredictorGraphRuntime, "_frozen", staticmethod(lambda _: None))
    first = PredictorGraphRuntime([model])
    first._cache_for(model).entries[("test",)] = object()
    with torch.no_grad():
        model.query_bias.add_(0.1)
    second = PredictorGraphRuntime([model])
    assert not second._cache_for(model).entries
    assert second.stats["cache_invalidations"] == 1


def test_persistent_cache_does_not_keep_predictor_alive(monkeypatch):
    monkeypatch.setattr(PredictorGraphRuntime, "_frozen", staticmethod(lambda _: None))

    def build():
        model, _, _ = predictor_inputs()
        runtime = PredictorGraphRuntime([model])
        runtime._cache_for(model).entries[("test",)] = object()
        return weakref.ref(model)

    reference = build()
    gc.collect()
    assert reference() is None


def test_real_tiny_qwen_features_feed_identical_predictor_core(tiny_stack):
    encoder, _reader = tiny_stack
    encoder.sensor = SensorConfig(pixels=4096, alpha=0.26, radius=0.1)
    model = (
        GazePredictor(
            GazePredictorConfig(
                feature_dim=64, dim=16, heads=2, frequencies=2, memory_slots=2, visit_grid=4
            )
        )
        .eval()
        .requires_grad_(False)
    )
    state = model.initial_state(torch.tensor([0.31, 0.73]))
    with torch.no_grad():
        observation = encoder.encode(
            torch.stack(frames(2, height=64, width=96)), state.fixation, True
        )
        times = dict(dt=0.3, horizon=0.3, elapsed=0.6)
        before = model(observation, state, **times)
        after = _predictor_core(
            model,
            observation,
            state,
            _host_boxes(observation),
            _metadata(model, observation, **times),
        )
    for name in before[0]:
        assert torch.equal(before[0][name], after[0][name])
    assert torch.equal(before[1], after[1])
    assert torch.equal(before[2], after[2])


@pytest.mark.parametrize("fovea", [False, True])
def test_source_size_is_mutable_input_instead_of_graph_specialization(fovea):
    model, observation, state = predictor_inputs(fovea=fovea)
    resized = resized_observation(observation, 2)
    runtime = PredictorGraphRuntime([], 8)
    assert runtime._key(model, observation, state) == runtime._key(model, resized, state)
    times = dict(dt=0.3, horizon=0.3, elapsed=0.6)
    assert torch.equal(_host_boxes(observation), _host_boxes(resized))
    before = _metadata(model, observation, **times)
    after = _metadata(model, resized, **times)
    assert torch.equal(before[:4], after[:4])
    assert torch.equal(before[4:] / 2, after[4:])


def test_one_cached_entry_replays_exactly_after_source_size_changes(monkeypatch):
    """Exercise real input-copy/replay plumbing with a CPU graph stand-in."""
    model, observation, state = predictor_inputs(fovea=False)
    runtime = PredictorGraphRuntime([], 8)
    runtime._caches[model] = _PredictorCache(_fingerprint(model))
    captures = []

    def capture(predictor, current, current_state, boxes, metadata):
        copied = replace(
            current,
            features=current.features.clone(),
            deep=current.deep.clone(),
            xy=current.xy.clone(),
            extent=current.extent.clone(),
        )
        copied_state = PredictorState(
            current_state.memory.clone(),
            current_state.visits.clone(),
            current_state.last_action.clone(),
        )
        entry = _Entry(copied, copied_state, boxes.clone(), metadata.clone(), None)

        class Graph:
            def replay(self):
                entry.outputs = _predictor_core(
                    predictor,
                    entry.observation,
                    entry.state,
                    entry.boxes,
                    entry.metadata,
                )

        entry.graph = Graph()
        captures.append(entry)
        return entry

    monkeypatch.setattr(runtime, "_capture", capture)
    times = dict(dt=0.3, horizon=0.3, elapsed=0.6)
    with torch.no_grad():
        for index, scale in enumerate([1.0, 2.0, 0.5, 3.0]):
            current = resized_observation(observation, scale)
            current = replace(
                current,
                features=current.features + index / 8,
                deep=current.deep - index / 16,
            )
            expected = model(current, state, **times)
            actual = runtime.forward(model, current, state, **times)
            for name in expected[0]:
                assert torch.equal(expected[0][name], actual[0][name])
            assert torch.equal(expected[1], actual[1])
            assert torch.equal(expected[2], actual[2])
    assert len(captures) == 1
    assert captures[0].observation.layout.size_hw == observation.layout.size_hw
    assert runtime.stats["graph_replays"] == 4


def test_input_shape_stride_and_arithmetic_settings_remain_specialized():
    model, observation, state = predictor_inputs()
    runtime = PredictorGraphRuntime([], 8)
    key = runtime._key(model, observation, state)
    changed = replace(observation, features=observation.features.double())
    assert runtime._key(model, changed, state) != key
    other_stride = observation.features.T.contiguous().T
    assert other_stride.stride() != observation.features.stride()
    assert runtime._key(model, replace(observation, features=other_stride), state) != key
    with torch.autocast("cuda", enabled=False):
        assert runtime._key(model, observation, state) == key


def test_resized_source_still_validates_narrow_cells_before_graph_capture():
    model, observation, state = predictor_inputs(fovea=False)
    tiny = resized_observation(observation, 1 / 32)
    runtime = PredictorGraphRuntime([], 8)
    runtime._caches[model] = _PredictorCache(_fingerprint(model))
    with torch.no_grad(), pytest.raises(ValueError, match="narrower than two source pixels"):
        runtime.forward(model, tiny, state, dt=0.3, horizon=0.3, elapsed=0.6)
    assert runtime.stats["graph_captures"] == 0
