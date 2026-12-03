"""Strict CPU parity for compiling Gaze's original float64 radial flow."""

import numpy as np
import pytest

from ocula.models import geometry as g
from ocula.runtime import flow
from ocula.runtime.flow import FlowParityError, GazeFlowRuntime, optimized_flow


def same_bits(left, right):
    assert left.dtype == right.dtype == np.float64
    assert np.array_equal(left.view(np.uint64), right.view(np.uint64))


@pytest.mark.parametrize("size", [(1080, 1920), (720, 1280), (480, 640), (321, 187), (64, 64)])
@pytest.mark.parametrize(
    "gaze",
    [
        (0.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (0.5, 0.5),
        (0.31, 0.73),
        (0.123456789, 0.987654321),
    ],
)
@pytest.mark.parametrize(
    "sensor",
    [
        g.SensorConfig(),
        g.SensorConfig(alpha=0.15, radius=0.08),
        g.SensorConfig(pixels=8192, alpha=0.3, radius=0.2),
    ],
)
def test_full_layout_is_bitwise_equal(size, gaze, sensor):
    reference = g.radial_layout(size, gaze, sensor)
    with optimized_flow() as runtime:
        actual = g.radial_layout(size, gaze, sensor)
    same_bits(reference.samples, actual.samples)
    same_bits(reference.patch_boxes(), actual.patch_boxes())
    same_bits(reference.token_centres(), actual.token_centres())
    same_bits(reference.token_extents(), actual.token_extents())
    assert actual.grid == reference.grid
    assert actual.gaze == reference.gaze
    assert runtime.stats["compiled_calls"] == 1
    assert runtime.stats["reference_checks"] == 1
    assert runtime.stats["parity_failures"] == 0


@pytest.mark.parametrize("size", [(1080, 1920), (321, 187), (64, 64), (8, 10000), (10000, 8)])
def test_the_compiled_flux_is_bitwise_equal(size):
    for gaze in [(0.0, 0.0), (0.5, 0.5), (0.123456789, 0.987654321)]:
        density = g.radial_density(size, gaze, g.SensorConfig())
        for left, right in zip(g._flux(size, density), flow._flux(size, density), strict=True):
            same_bits(left, right)


def test_random_points_and_inputs_are_unchanged():
    rng = np.random.default_rng(91)
    size = (1080, 1920)
    x, y = rng.uniform(0, size[1], 1000), rng.uniform(0, size[0], 1000)
    originals = x.copy(), y.copy()
    runtime = GazeFlowRuntime()
    for gaze in rng.uniform(0, 1, (20, 2)):
        density = g.radial_density(size, tuple(gaze), g.SensorConfig())
        expected = runtime.original(x, y, size, density)
        actual = runtime.flow(x, y, size, density)
        for a, b in zip(expected, actual, strict=True):
            same_bits(a, b)
    same_bits(x, originals[0])
    same_bits(y, originals[1])
    assert runtime.stats["reference_checks"] == 1
    assert runtime.stats["compiled_calls"] == 20


def test_empty_and_boundary_points_match_original():
    size = (480, 640)
    density = g.radial_density(size, (0.0, 1.0), g.SensorConfig())
    runtime = GazeFlowRuntime()
    for x, y in [
        (np.array([]), np.array([])),
        (np.array([0.0, 640.0, 0.0, 640.0]), np.array([0.0, 0.0, 480.0, 480.0])),
    ]:
        expected = runtime.original(x, y, size, density)
        actual = runtime.flow(x, y, size, density)
        for a, b in zip(expected, actual, strict=True):
            same_bits(a, b)


def test_unsupported_float32_and_noncontiguous_inputs_fall_back():
    size = (480, 640)
    density = g.radial_density(size, (0.3, 0.7), g.SensorConfig())
    runtime = GazeFlowRuntime()
    pairs = [
        (np.array([0, 25], dtype=np.float32), np.array([0, 25], dtype=np.float32)),
        (np.arange(8, dtype=np.float64)[::2], np.arange(8, dtype=np.float64)[::2]),
    ]
    for x, y in pairs:
        expected = runtime.original(x, y, size, density)
        actual = runtime.flow(x, y, size, density)
        for a, b in zip(expected, actual, strict=True):
            assert np.array_equal(a, b)
    assert runtime.stats["fallback_calls"] == 2
    assert runtime.stats["compiled_calls"] == 0


def test_first_use_drift_is_fail_closed(monkeypatch):
    class WrongKernel:
        signatures = ("already compiled",)

        def __call__(self, x, y, *_args):
            return x.copy(), y.copy()

    source, corners, _ = flow._kernel()
    monkeypatch.setattr(flow, "_kernel", lambda: (source, corners, WrongKernel()))
    size = (480, 640)
    density = g.radial_density(size, (0.3, 0.7), g.SensorConfig())
    runtime = GazeFlowRuntime()
    x, y = np.array([80.0]), np.array([100.0])
    with pytest.raises(FlowParityError, match="differs"):
        runtime.flow(x, y, size, density)
    with pytest.raises(FlowParityError, match="previously failed"):
        runtime.flow(x, y, size, density)
    assert runtime.stats["parity_failures"] == 1
    assert runtime.stats["compiled_calls"] == 0


def test_context_restores_original_even_after_error():
    original = g._flow
    with pytest.raises(ValueError, match="deliberate"), optimized_flow() as runtime:
        assert g._flow == runtime.flow
        raise ValueError("deliberate")
    assert g._flow is original
    assert flow._ACTIVE is None


def test_nested_context_does_not_mutate_outer():
    original = g._flow
    with optimized_flow() as outer:
        with pytest.raises(RuntimeError, match="overlapping"), optimized_flow():
            pass
        assert g._flow == outer.flow
    assert g._flow is original
