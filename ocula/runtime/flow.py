"""Numba compilation of geometry's float64 radial flow: the same RK4 steps, density and bilinear
interpolation, and the same arithmetic around the SciPy Poisson solve (the source on the cells,
the flux at their corners), the solve itself unchanged, no approximation or lower precision.

Compilation is lazy and its actual wall time is recorded, never subtracted from an enclosing
inference measurement. optimized_flow swaps ``geometry._flow`` while open; the fast runtime and the
evaluator's and trainers' --compiled-flow use it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
from scipy.fft import dctn, idctn

from ocula.models import geometry

RUNTIME_VERSION = "gaze_float64_rk4_numba_v1"
_KERNEL: Any = None
_NUMBA_VERSION: str | None = None
_ACTIVE: GazeFlowRuntime | None = None


class FlowParityError(RuntimeError):
    """The compiled integrator did not reproduce the original flow exactly."""


def _kernel() -> Any:
    """Import numba and compile the kernels on first use: the Poisson solve's source and the
    flux at the cells' corners (geometry._flux around its DCTs), and the RK4 integrator."""
    global _KERNEL, _NUMBA_VERSION
    if _KERNEL is not None:
        return _KERNEL
    import numba

    _NUMBA_VERSION = numba.__version__

    @numba.njit(fastmath=False, cache=False)
    def source(xs, ys, cx, cy, scale, alpha, floor, mass):
        # 1 - rho at the cells (geometry.RadialDensity.__call__), one operation at a time
        out = np.empty((len(ys), len(xs)))
        for j in range(len(ys)):
            dy = ys[j] - cy
            for i in range(len(xs)):
                dx = xs[i] - cx
                relative = math.sqrt(dx * dx + dy * dy) / scale
                out[j, i] = 1.0 - (floor + alpha * (1.0 / (1.0 + relative * relative)) / mass)
        return out

    @numba.njit(fastmath=False, cache=False)
    def corners(phi, hx, hy):
        # differences across the cell faces, zero through the frame's edge, averaged at corners
        ny, nx = phi.shape
        across, down = np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
        for j in range(ny):
            for i in range(1, nx):
                across[j, i] = (phi[j, i] - phi[j, i - 1]) / hx
        for j in range(1, ny):
            for i in range(nx):
                down[j, i] = (phi[j, i] - phi[j - 1, i]) / hy
        gx, gy = np.empty((ny + 1, nx + 1)), np.empty((ny + 1, nx + 1))
        for i in range(nx + 1):
            gx[0, i], gx[ny, i] = across[0, i], across[ny - 1, i]
            for j in range(1, ny):
                gx[j, i] = (across[j, i] + across[j - 1, i]) / 2.0
        for j in range(ny + 1):
            gy[j, 0], gy[j, nx] = down[j, 0], down[j, nx - 1]
            for i in range(1, nx):
                gy[j, i] = (down[j, i] + down[j, i - 1]) / 2.0
        return gx, gy

    @numba.njit(fastmath=False, cache=False, inline="always")
    def velocity(x, y, at, field):
        # Keep each arithmetic operation in NumPy's source order. In particular,
        # retain sqrt followed by division and square instead of cancelling it.
        gx, gy, nx, ny, xscale, yscale, cx, cy, scale, alpha, floor, mass = field
        u = min(max(x * xscale, 0.0), float(nx))
        v = min(max(y * yscale, 0.0), float(ny))
        i, j = min(int(u), nx - 1), min(int(v), ny - 1)
        u, v = u - i, v - j
        a = j * (nx + 1) + i
        b = a + nx + 1
        dx, dy = x - cx, y - cy
        distance = math.sqrt(dx * dx + dy * dy)
        relative = distance / scale
        density = floor + alpha * (1.0 / (1.0 + relative * relative)) / mass
        mobility = 1.0 + at * (density - 1.0)
        upper, lower = gx[a], gx[b]
        upper = upper + u * (gx[a + 1] - upper)
        lower = lower + u * (gx[b + 1] - lower)
        vx = (upper + v * (lower - upper)) / mobility
        upper, lower = gy[a], gy[b]
        upper = upper + u * (gy[a + 1] - upper)
        lower = lower + u * (gy[b + 1] - lower)
        vy = (upper + v * (lower - upper)) / mobility
        return vx, vy

    @numba.njit(fastmath=False, cache=False)
    def integrate(x, y, gx, gy, nx, ny, width, height, cx, cy, scale, alpha, floor, mass, steps):
        # Each RK4 stage runs over all points before the next, so consecutive iterations are
        # independent and the CPU overlaps their divisions and square roots; every point keeps
        # its scalar operations and their order.
        n = len(x)
        px, py = x.copy(), y.copy()
        k = np.empty((8, n))
        k1x, k1y, k2x, k2y, k3x, k3y, k4x, k4y = k
        dt = 1.0 / steps
        half = dt / 2.0
        sixth = dt / 6.0
        xscale, yscale = nx / width, ny / height
        field = (gx, gy, nx, ny, xscale, yscale, cx, cy, scale, alpha, floor, mass)
        for step in range(steps):
            at = step * dt
            for p in range(n):
                k1x[p], k1y[p] = velocity(px[p], py[p], at, field)
            for p in range(n):
                k2x[p], k2y[p] = velocity(
                    px[p] + half * k1x[p], py[p] + half * k1y[p], at + half, field
                )
            for p in range(n):
                k3x[p], k3y[p] = velocity(
                    px[p] + half * k2x[p], py[p] + half * k2y[p], at + half, field
                )
            for p in range(n):
                k4x[p], k4y[p] = velocity(px[p] + dt * k3x[p], py[p] + dt * k3y[p], at + dt, field)
            for p in range(n):
                px[p] = px[p] + sixth * (k1x[p] + 2.0 * k2x[p] + 2.0 * k3x[p] + k4x[p])
                py[p] = py[p] + sixth * (k1y[p] + 2.0 * k2y[p] + 2.0 * k3y[p] + k4y[p])
        out_x, out_y = np.empty_like(x), np.empty_like(y)
        for p in range(n):
            out_x[p] = min(max(px[p], 0.0), width)
            out_y[p] = min(max(py[p], 0.0), height)
        return out_x, out_y

    _KERNEL = source, corners, integrate
    return _KERNEL


def _flux(
    size_hw: tuple[int, int], density: geometry.RadialDensity
) -> tuple[np.ndarray, np.ndarray]:
    """geometry._flux with the arithmetic around its SciPy DCTs compiled."""
    source, corners, _ = _kernel()
    height, width = size_hw
    xs, ys = geometry._cells(size_hw)
    cells = source(
        xs, ys, *density.centre, density.scale, density.alpha, density.floor, density.mass
    )
    spectrum = dctn(cells, type=2, norm="ortho") / geometry._eigen(size_hw)
    spectrum[0, 0] = 0.0
    return corners(idctn(spectrum, type=2, norm="ortho"), width / len(xs), height / len(ys))


class GazeFlowRuntime:
    """A callable exact integrator with setup counters and a first-use parity gate.

    Constructing an instance does not import Numba or compile anything. The first
    supported execution is compared with the original NumPy implementation; any
    mismatch raises before a warp is returned and disables compiled execution.
    Unsupported array layouts fall back to the original rather than changing its
    public contract.
    """

    def __init__(self) -> None:
        self.original = geometry._flow
        self._verified = False
        self._failed = False
        self._counts: dict[str, float | int] = dict(
            calls=0,
            compiled_calls=0,
            fallback_calls=0,
            compiler_initializations=0,
            setup_wall_s=0.0,
            reference_checks=0,
            reference_check_wall_s=0.0,
            parity_failures=0,
        )

    def identity(self) -> dict:
        """The runtime's version, the Numba version and the integrator's step count."""
        return dict(
            runtime=RUNTIME_VERSION, numba_version=_NUMBA_VERSION, steps=geometry.FLOW_STEPS
        )

    @property
    def stats(self) -> dict:
        """Call, fallback, compilation and parity-check counters and wall times, and whether the
        first compiled call was verified or failed."""
        return dict(self._counts, verified_first=self._verified, failed=self._failed)

    @staticmethod
    def _supported(x: object, y: object) -> bool:
        return (
            isinstance(x, np.ndarray)
            and isinstance(y, np.ndarray)
            and x.dtype == np.float64
            and y.dtype == np.float64
            and x.ndim == 1
            and y.shape == x.shape
            and x.flags.c_contiguous
            and y.flags.c_contiguous
            and np.isfinite(x).all()
            and np.isfinite(y).all()
        )

    def flow(
        self,
        x: np.ndarray,
        y: np.ndarray,
        size_hw: tuple[int, int],
        density: geometry.RadialDensity,
    ) -> tuple[np.ndarray, np.ndarray]:
        """`geometry._flow` through the compiled kernel; inputs it does not support run the
        original. The first compiled result must equal the original's exactly, or FlowParityError
        is raised, then and on every later call."""
        self._counts["calls"] += 1
        if self._failed:
            raise FlowParityError("compiled Gaze flow previously failed exact parity")
        if not self._supported(x, y):
            self._counts["fallback_calls"] += 1
            return self.original(x, y, size_hw, density)
        height, width = size_hw
        setup_start = time.perf_counter()
        kernel = _kernel()[2]
        compiling = not kernel.signatures
        gx, gy = _flux(size_hw, density)
        ny, nx = gx.shape[0] - 1, gx.shape[1] - 1
        result = kernel(
            x,
            y,
            gx.ravel(),
            gy.ravel(),
            nx,
            ny,
            float(width),
            float(height),
            float(density.centre[0]),
            float(density.centre[1]),
            float(density.scale),
            float(density.alpha),
            float(density.floor),
            float(density.mass),
            geometry.FLOW_STEPS,
        )
        if compiling:
            self._counts["compiler_initializations"] += 1
            self._counts["setup_wall_s"] += time.perf_counter() - setup_start
        if not self._verified:
            check_start = time.perf_counter()
            expected = self.original(x, y, size_hw, density)
            self._counts["reference_checks"] += 1
            self._counts["reference_check_wall_s"] += time.perf_counter() - check_start
            if any(not np.array_equal(a, b) for a, b in zip(expected, result, strict=True)):
                self._counts["parity_failures"] += 1
                self._failed = True
                raise FlowParityError("compiled Gaze flow differs from the original float64 RK4")
            self._verified = True
        self._counts["compiled_calls"] += 1
        return result


@contextmanager
def optimized_flow() -> Iterator[GazeFlowRuntime]:
    """``geometry._flow`` compiled while the context is open; nested contexts are refused."""
    global _ACTIVE
    if _ACTIVE is not None:
        raise RuntimeError("overlapping Gaze flow contexts are not supported")
    runtime = GazeFlowRuntime()
    _ACTIVE = runtime
    geometry._flow = runtime.flow
    try:
        yield runtime
    finally:
        geometry._flow = runtime.original
        _ACTIVE = None
