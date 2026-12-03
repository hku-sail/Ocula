"""The exact sensor execution of foveated reads (ocula.runtime.sensor)."""

import json

import numpy as np
import pytest
import torch

from ocula.models import geometry as g
from ocula.runtime.sensor import _kernel, optimized_sensor, raster_plan


@pytest.mark.parametrize("size", [(64, 96), (96, 64), (127, 193), (1080, 1920)])
@pytest.mark.parametrize("gaze", [(0.5, 0.5), (0.08, 0.89)])
def test_exact_plan_and_pixels(size, gaze):
    layout = g.sensor_layout(size, gaze, True, g.SensorConfig(pixels=4096))
    a, b = g.raster_plan(layout, torch.device("cpu")), raster_plan(layout, torch.device("cpu"))
    assert a[:4] == b[:4] and torch.equal(a[4], b[4])
    assert len(a[5]) == len(b[5])
    for left, right in zip(a[5], b[5], strict=True):
        assert left[0] == right[0]
        assert all(torch.equal(x, y) for x, y in zip(left[1:], right[1:], strict=True))
    frame = torch.from_numpy(np.random.default_rng(47).integers(0, 256, (3, *size), dtype=np.uint8))
    assert torch.equal(g.planned_raster(frame, a), g.planned_raster(frame, b))


@pytest.mark.parametrize("size", [(480, 854), (1080, 1920), (8, 10000)])
def test_the_footprint_products_are_bitwise_equal(size):
    samples = g.sensor_layout(size, (0.31, 0.73), True, g.SensorConfig(pixels=4096)).samples
    a, b, c, d = (g.sample_jacobian(samples)[..., i, j] for i in (0, 1) for j in (0, 1))
    expected = np.stack([a * a + b * b, c * c + d * d, a * c + b * d, a * d - b * c])
    assert _kernel()(samples).tobytes() == expected.tobytes()


def test_the_context_yields_the_planner_and_compiles_the_flow_only_inside():
    planner, flow = g.raster_plan, g._flow
    with pytest.raises(LookupError), optimized_sensor() as sensor:
        assert sensor.raster_plan is raster_plan
        assert g._flow == sensor.flow.flow
        json.dumps(dict(identity=sensor.identity(), stats=sensor.stats))
        raise LookupError("caller failed")
    assert (g.raster_plan, g._flow) == (planner, flow)
