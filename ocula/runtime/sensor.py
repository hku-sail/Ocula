"""Exact execution changes for the foveated sensor, available to every read.

No sensor equation, integration step, sample coordinate or interpolation kernel
is changed. Uniform/dense reads continue to use their original uniform raster.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np
import torch

from ocula.models import geometry as g
from ocula.runtime.flow import GazeFlowRuntime, optimized_flow


@functools.cache
def _kernel() -> Callable[[np.ndarray], np.ndarray]:
    """Import numba and compile the footprint kernel on first use."""
    import numba

    patch = g.PATCH

    @numba.njit(fastmath=False, cache=False, inline="always")
    def slope(line, k, within):
        # np.gradient of `line` at k, `within` its patch: one-sided at the patch's edges
        if within == 0:
            return line[k + 1] - line[k]
        if within == patch - 1:
            return line[k] - line[k - 1]
        return (line[k + 1] - line[k - 1]) / 2.0

    @numba.njit(fastmath=False, cache=False)
    def moments(samples):
        # geometry.sample_jacobian and footprint's J J^T entries and determinant, one operation at
        # a time: a, b = d(source x) / d(column, row), c, d = the same for source y
        _, height, width = samples.shape
        m00, m11, m01, det = out = np.empty((4, height, width))
        for row in range(height):
            i = row % patch
            for col in range(width):
                j = col % patch
                a, c = slope(samples[0, row], col, j), slope(samples[1, row], col, j)
                b, d = slope(samples[0, :, col], row, i), slope(samples[1, :, col], row, i)
                m00[row, col] = a * a + b * b
                m11[row, col] = c * c + d * d
                m01[row, col] = a * c + b * d
                det[row, col] = a * d - b * c
        return out

    return moments


def raster_plan(layout: g.SampledLayout, device: torch.device) -> tuple:
    """The evaluator's raster plan with its footprint products compiled, its tap grid built on the
    device and its level indices computed on CPU.

    The jacobian and the products of the footprint are compiled; its square root, hypot and
    arctangent, the pyramid levels and the taps' trigonometry are the same NumPy calls as geometry's
    (one libm). The pixels' coordinates, tap half spans and trigonometry, the taps and the frame
    size go up in one float64 upload; the device repeats geometry's tap arithmetic one operation at
    a time before the same float32 cast, dividing by a device tensor, since CUDA divides by a host
    scalar through its reciprocal. The reference first casts shares to float32, then calls CUDA
    nonzero. Keep that cast before choosing indices: tiny float64 shares may round to zero. The
    levels' indices go up in one upload. Tensor indexing and all rendering operations remain on the
    original path.
    """
    x, y = layout.samples
    m00, m11, m01, det = _kernel()(layout.samples)
    major = np.sqrt((m00 + m11) / 2 + np.hypot((m00 - m11) / 2, m01))
    minor = np.abs(det) / np.maximum(major, 1e-12)
    angle = 0.5 * np.arctan2(2 * m01, m00 - m11)
    height, width = layout.size_hw
    major, minor = np.maximum(major, 1.0), np.maximum(minor, 1.0)
    level = np.maximum(np.log2(minor) - g.LEVEL_BIAS, 0.0).ravel()
    sizes = [(height, width)]
    while len(sizes) <= math.ceil(level.max()) and min(sizes[-1]) > 1:
        sizes.append(((sizes[-1][0] + 1) // 2, (sizes[-1][1] + 1) // 2))
    level = np.minimum(level, len(sizes) - 1)
    span = g.TAP_SPAN / 2 * np.sqrt(np.maximum(major**2 - minor**2, 0.0))
    shares = np.maximum(1 - np.abs(level - np.arange(len(sizes))[:, None]), 0.0).astype(np.float32)
    keeps = [np.flatnonzero(row) for row in shares]
    pixels, taps = x.size, len(g._TAPS)
    fields = (x, y, span, np.cos(angle), np.sin(angle))
    host = np.concatenate([*(f.ravel() for f in fields), g._TAPS, g._TAP_WEIGHTS, (width, height)])
    per_pixel, tap_at, tap_weights, extent = (
        torch.from_numpy(host).to(device).split([5 * pixels, taps, taps, 2])
    )
    px, py, span, cos, sin = per_pixel.view(5, pixels, 1)
    offsets = span * tap_at
    tap_x, tap_y = px + offsets * cos, py + offsets * sin
    points = torch.stack([2 * tap_x / extent[0] - 1, 2 * tap_y / extent[1] - 1], -1)[None].float()
    weights = tap_weights.float()
    shares = torch.from_numpy(shares).to(device)
    keeps = torch.from_numpy(np.concatenate(keeps)).to(device).split([len(k) for k in keeps])
    steps = [
        (index, keep, points[:, keep], shares[index, keep])
        for index, keep in enumerate(keeps)
        if len(keep)
    ]
    return device, len(sizes), x.shape, points.shape[1], weights, steps


class SensorInferenceRuntime:
    """The exact sensor of every foveated read: `raster_plan` and the compiled flow."""

    raster_plan = staticmethod(raster_plan)

    def __init__(self, flow: GazeFlowRuntime) -> None:
        self.flow = flow

    def identity(self) -> dict:
        """Version of the exact sensor execution and of its compiled flow."""
        return dict(runtime="exact_sensor_execution_v1", flow=self.flow.identity())

    @property
    def stats(self) -> dict:
        """The compiled flow's counters."""
        return dict(flow=self.flow.stats)


@contextmanager
def optimized_sensor() -> Iterator[SensorInferenceRuntime]:
    """The exact sensor while the context is open; the flow is compiled for it (runtime/flow.py
    swaps ``geometry._flow``)."""
    with optimized_flow() as flow:
        yield SensorInferenceRuntime(flow)
