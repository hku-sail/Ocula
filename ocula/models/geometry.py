"""The foveated sensor: where the 16-pixel patches of one frame are read from.

A frame is read as a grid of reader tokens, each 2 x 2 patches of 16 x 16 pixels, on the native
Qwen3-VL grid of the token budget. A uniform read is that grid's native raster. A foveated read
warps the whole frame: the native raster's patch corners flow to the isotropic density

    rho(x) = floor + alpha k(|x - g|) / mass,    k(d) = 1 / (1 + (d / s)^2),

a Cauchy profile of scale s = 2 radius sqrt(H W / pi) around the gaze g, in source pixels
(Dacorogna-Moser: Laplace(phi) = 1 - rho with zero normal derivative on the frame edge, then
v_t = grad(phi) / (1 + t (rho - 1)) from t = 0 to 1), and each patch is filled bilinearly between
its corners. The peak is constant: rho(g; g) keeps its value at a centred gaze, and the share of
the profile the frame cuts off near an edge returns to the uniform floor. The flow keeps the frame
edge and moves continuously with the gaze, and every output pixel is read through its own footprint
(`general_raster`). Positions are measured on the read's own token grid.
"""

from __future__ import annotations

import functools
import itertools
import math
import weakref
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TypeAlias, cast

import numpy as np
import torch
import torch.nn.functional as F
from scipy.fft import dctn, idctn
from torch import Tensor

PATCH = 16
UNIT = 2 * PATCH  # one reader token: 2 x 2 patches


@dataclass(frozen=True)
class SensorConfig:
    """The token budget and the shape of the fovea."""

    pixels: int = 32768  # the read's budget: its token grid is the native grid at this size
    alpha: float = 0.26  # the fovea's share of the density; 0 reads uniformly
    # the profile's scale: a disc of the area of a box this wide (per axis) around the gaze
    radius: float = 0.10

    def __post_init__(self) -> None:
        if self.pixels < UNIT**2:
            raise ValueError(f"pixels must be at least {UNIT**2}")
        if not (math.isfinite(self.alpha) and math.isfinite(self.radius)):
            raise ValueError("alpha and radius must be finite")
        if not 0 <= self.alpha < 1:
            raise ValueError("alpha must lie in [0, 1)")
        if self.radius <= 0:
            raise ValueError("radius must be positive")


def token_grid(size_hw: tuple[int, int], pixels: int) -> tuple[int, int]:
    """Reader tokens (rows, cols) of a frame's native read: the source aspect on sides that are
    multiples of 32, about `pixels`."""
    height, width = size_hw
    scale = math.sqrt(pixels / (height * width))
    return max(1, round(height * scale / UNIT)), max(1, round(width * scale / UNIT))


@dataclass(frozen=True, eq=False)
class Layout:
    """A lattice of rectangular patches: the uniform read, or the lattice twin of a foveated one.

    Patches are ordered as Qwen3-VL merges them: tokens row-major, and within a token its top-left,
    top-right, bottom-left and bottom-right patches.
    """

    size_hw: tuple[int, int]
    grid: tuple[int, int]  # reader tokens (rows, cols)
    gaze: tuple[float, float]  # normalized (x, y)
    fovea: bool  # a lattice twin keeps its read's flag
    xs: np.ndarray  # (2 cols + 1,) column boundaries, source pixels
    ys: np.ndarray  # (2 rows + 1,) row boundaries

    def __post_init__(self) -> None:
        self.xs.setflags(write=False)
        self.ys.setflags(write=False)

    @property
    def tokens(self) -> int:
        return self.grid[0] * self.grid[1]

    @property
    def patches(self) -> int:
        return 4 * self.tokens

    def _merge_order(self, per_patch: np.ndarray) -> np.ndarray:
        """(2 rows, 2 cols, ...) lattice values -> (patches, ...) in merge order."""
        rows, cols = self.grid
        tail = per_patch.shape[2:]
        values = per_patch.reshape(rows, 2, cols, 2, *tail).swapaxes(1, 2)
        return values.reshape(-1, *tail)

    def patch_boxes(self) -> np.ndarray:
        """(patches, 4): each patch's x0, y0, x1, y1 in source pixels."""
        xs, ys = self.xs[None], self.ys[:, None]
        lattice = np.stack(np.broadcast_arrays(xs[:, :-1], ys[:-1], xs[:, 1:], ys[1:]), axis=-1)
        return self._merge_order(lattice)

    def patch_centres(self) -> np.ndarray:
        """(patches, 2) patch centres (x, y), normalized to the source."""
        height, width = self.size_hw
        boxes = self.patch_boxes()
        return np.stack(
            [(boxes[:, 0] + boxes[:, 2]) / (2 * width), (boxes[:, 1] + boxes[:, 3]) / (2 * height)],
            axis=-1,
        )

    def token_centres(self) -> np.ndarray:
        """(tokens, 2) the mean of each token's four patch centres, normalized."""
        return self.patch_centres().reshape(-1, 4, 2).mean(1)

    def token_extents(self) -> np.ndarray:
        """(tokens, 2) each token's width and height, normalized to the source."""
        height, width = self.size_hw
        boxes = self.patch_boxes().reshape(-1, 4, 4)
        return np.stack(
            [
                (boxes[:, :, 2].max(1) - boxes[:, :, 0].min(1)) / width,
                (boxes[:, :, 3].max(1) - boxes[:, :, 1].min(1)) / height,
            ],
            axis=-1,
        )


@dataclass(frozen=True, eq=False)
class SampledLayout:
    """A foveated read: the source point of every pixel of its (32 rows, 32 cols) raster.

    Patches are the raster's 16 x 16 blocks, in the merge order of `Layout`; their centres and
    boxes are computed once and read-only (the encoder, the predictor and the Reader read them).
    """

    size_hw: tuple[int, int]
    grid: tuple[int, int]  # reader tokens (rows, cols)
    gaze: tuple[float, float]  # normalized (x, y)
    fovea: bool
    samples: np.ndarray  # (2, 32 rows, 32 cols) source x and y of each output pixel centre

    def __post_init__(self) -> None:
        object.__setattr__(self, "samples", np.asarray(self.samples, dtype=np.float64))
        self.samples.setflags(write=False)

    @property
    def tokens(self) -> int:
        return self.grid[0] * self.grid[1]

    @property
    def patches(self) -> int:
        return 4 * self.tokens

    def _patch_samples(self) -> np.ndarray:
        """(patches, 2, 16, 16) each patch's samples, in merge order."""
        rows, cols = self.grid
        blocks = self.samples.reshape(2, rows, 2, PATCH, cols, 2, PATCH)
        return blocks.transpose(1, 4, 2, 5, 0, 3, 6).reshape(-1, 2, PATCH, PATCH)

    def patch_centres(self) -> np.ndarray:
        """(patches, 2) the mean of each patch's samples (x, y), normalized to the source."""
        return self._centres

    def patch_boxes(self) -> np.ndarray:
        """(patches, 4) x0, y0, x1, y1: each patch's sample bounding box grown by half the mean
        sample spacing along the raster's rows and columns, cut to the frame (may overlap)."""
        return self._boxes

    @functools.cached_property
    def _centres(self) -> np.ndarray:
        height, width = self.size_hw
        centres = self._patch_samples().mean((2, 3)) / (width, height)
        centres.setflags(write=False)
        return centres

    @functools.cached_property
    def _boxes(self) -> np.ndarray:
        height, width = self.size_hw
        points = self._patch_samples()
        across = np.linalg.norm(np.diff(points, axis=3), axis=1).mean((1, 2))
        down = np.linalg.norm(np.diff(points, axis=2), axis=1).mean((1, 2))
        grow = np.stack([across, down], -1) / 2
        boxes = np.concatenate([points.min((2, 3)) - grow, points.max((2, 3)) + grow], -1)
        boxes = np.clip(boxes, 0.0, [width, height, width, height])
        boxes.setflags(write=False)
        return boxes

    def token_centres(self) -> np.ndarray:
        """(tokens, 2) the mean of each token's four patch centres, normalized."""
        return self.patch_centres().reshape(-1, 4, 2).mean(1)

    def token_extents(self) -> np.ndarray:
        """(tokens, 2) the width and height of the box around each token's patch boxes,
        normalized to the source."""
        height, width = self.size_hw
        boxes = self.patch_boxes().reshape(-1, 4, 4)
        return (boxes[:, :, 2:].max(1) - boxes[:, :, :2].min(1)) / (width, height)


AnyLayout: TypeAlias = Layout | SampledLayout


def sampled(layout: Layout) -> SampledLayout:
    """The lattice as a sample map: each patch at 16 x 16 points evenly inside its rectangle."""
    offsets = (np.arange(PATCH) + 0.5) / PATCH

    def points(bounds: np.ndarray) -> np.ndarray:
        """(cells + 1,) boundaries -> (16 cells,) pixel centres."""
        return (bounds[:-1, None] + offsets * np.diff(bounds)[:, None]).reshape(-1)

    rows, cols = layout.grid
    xs = np.broadcast_to(points(layout.xs), (UNIT * rows, UNIT * cols))
    ys = np.broadcast_to(points(layout.ys)[:, None], xs.shape)
    return SampledLayout(layout.size_hw, layout.grid, layout.gaze, layout.fovea, np.stack([xs, ys]))


def lattice_twin(layout: AnyLayout) -> Layout:
    """The read's lattice with uniform boundaries: where each patch lies in a uniform read."""
    height, width = layout.size_hw
    rows, cols = layout.grid
    return Layout(
        layout.size_hw,
        layout.grid,
        layout.gaze,
        layout.fovea,
        np.linspace(0.0, width, 2 * cols + 1),
        np.linspace(0.0, height, 2 * rows + 1),
    )


POISSON_CELLS = 192  # cells of the density flow's potential along the frame's long side
FLOW_STEPS = 32  # RK4 steps from t = 0 to 1


@dataclass(frozen=True)
class RadialDensity:
    """rho(x, y) = floor + alpha k(|(x, y) - centre|) / mass in source pixels, of mean 1 on the
    Poisson cells, k(d) = 1 / (1 + (d / scale)^2)."""

    centre: tuple[float, float]  # the gaze
    scale: float  # 2 radius sqrt(H W / pi)
    alpha: float
    floor: float = 1.0
    mass: float = 1.0

    def kernel(self, d: np.ndarray) -> np.ndarray:
        return 1 / (1 + (d / self.scale) ** 2)

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        d = np.sqrt((x - self.centre[0]) ** 2 + (y - self.centre[1]) ** 2)
        return self.floor + self.alpha * self.kernel(d) / self.mass


def _cells(size_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Centres x and y of the about square Poisson cells tiling the frame."""
    height, width = size_hw
    nx = max(1, round(POISSON_CELLS * width / max(size_hw)))
    ny = max(1, round(POISSON_CELLS * height / max(size_hw)))
    return (np.arange(nx) + 0.5) * width / nx, (np.arange(ny) + 0.5) * height / ny


def _kernel_mean(size_hw: tuple[int, int], shape: RadialDensity) -> float:
    """The mean over the Poisson cells of `shape`'s kernel around its centre."""
    xs, ys = _cells(size_hw)
    x, y = shape.centre
    return float(shape.kernel(np.hypot(xs[None] - x, ys[:, None] - y)).mean())


@functools.cache
def _centred_mean(size_hw: tuple[int, int], scale: float) -> float:
    """`_kernel_mean` at a centred gaze: it depends only on the frame size and the scale."""
    height, width = size_hw
    return _kernel_mean(size_hw, RadialDensity((width / 2, height / 2), scale, 0.0))


def radial_density(
    size_hw: tuple[int, int], gaze: tuple[float, float], config: SensorConfig
) -> RadialDensity:
    """The fovea's density at a normalized gaze on a frame of `size_hw`, its peak held at the value
    it has at a centred gaze."""
    height, width = size_hw
    shape = RadialDensity(
        (gaze[0] * width, gaze[1] * height),
        2 * config.radius * math.sqrt(width * height / math.pi),
        config.alpha,
    )
    inside = _kernel_mean(size_hw, shape)
    peak, centred = float(shape.kernel(np.array(0.0))), _centred_mean(size_hw, shape.scale)
    if peak - centred < 1e-6 * peak:
        raise ValueError("a constant peak needs a fovea narrower than the frame")
    mass = centred * (peak - inside) / (peak - centred)
    floor = 1 - config.alpha * inside / mass
    if floor <= 0:
        raise ValueError("a constant peak left no uniform floor")
    return replace(shape, floor=floor, mass=mass)


@functools.cache
def _eigen(size_hw: tuple[int, int]) -> np.ndarray:
    """The Laplacian's eigenvalues on the Poisson cells' DCT-II modes, the constant mode's set to
    1 so the solve can divide by them; once per frame size."""
    height, width = size_hw
    xs, ys = _cells(size_hw)
    nx, ny = len(xs), len(ys)
    hx, hy = width / nx, height / ny
    eigen = (2 * np.cos(np.pi * np.arange(ny) / ny) - 2)[:, None] / hy**2
    eigen = eigen + (2 * np.cos(np.pi * np.arange(nx) / nx) - 2) / hx**2
    eigen[0, 0] = 1.0
    eigen.setflags(write=False)
    return eigen


def _flux(size_hw: tuple[int, int], density: RadialDensity) -> tuple[np.ndarray, np.ndarray]:
    """grad(phi) at the Poisson cells' corners, Laplace(phi) = 1 - rho with zero normal derivative
    (DCT-II): differences across the cell faces, zero through the edge, averaged at corners."""
    height, width = size_hw
    xs, ys = _cells(size_hw)
    hx, hy = width / len(xs), height / len(ys)
    spectrum = dctn(1 - density(xs[None], ys[:, None]), type=2, norm="ortho") / _eigen(size_hw)
    spectrum[0, 0] = 0.0
    phi = idctn(spectrum, type=2, norm="ortho")
    across = np.pad(np.diff(phi, axis=1) / hx, ((0, 0), (1, 1)))  # (ny, nx + 1) faces
    down = np.pad(np.diff(phi, axis=0) / hy, ((1, 1), (0, 0)))  # (ny + 1, nx) faces
    gx = np.concatenate([across[:1], (across[1:] + across[:-1]) / 2, across[-1:]])
    gy = np.concatenate([down[:, :1], (down[:, 1:] + down[:, :-1]) / 2, down[:, -1:]], axis=1)
    return gx, gy


def _flow(
    x: np.ndarray, y: np.ndarray, size_hw: tuple[int, int], density: RadialDensity
) -> tuple[np.ndarray, np.ndarray]:
    """Points carried by v_t = grad(phi) / (1 + t (rho - 1)) from t = 0 to 1 (RK4), grad(phi)
    bilinear between the cells' corners and rho exact: uniform points end at density rho."""
    height, width = size_hw
    gx, gy = _flux(size_hw, density)
    ny, nx = gx.shape[0] - 1, gx.shape[1] - 1
    gx, gy = gx.ravel(), gy.ravel()

    def velocity(x: np.ndarray, y: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        u = np.minimum(np.maximum(x * (nx / width), 0), nx)
        v = np.minimum(np.maximum(y * (ny / height), 0), ny)
        i, j = np.minimum(u.astype(np.intp), nx - 1), np.minimum(v.astype(np.intp), ny - 1)
        u, v = u - i, v - j
        a = j * (nx + 1) + i
        b = a + nx + 1
        mobility = 1 + t * (density(x, y) - 1)
        out = []
        for g in (gx, gy):
            upper, lower = g.take(a), g.take(b)
            upper = upper + u * (g.take(a + 1) - upper)
            lower = lower + u * (g.take(b + 1) - lower)
            out.append((upper + v * (lower - upper)) / mobility)
        return out[0], out[1]

    dt = 1 / FLOW_STEPS
    for step in range(FLOW_STEPS):
        t = step * dt
        k1 = velocity(x, y, t)
        k2 = velocity(x + dt / 2 * k1[0], y + dt / 2 * k1[1], t + dt / 2)
        k3 = velocity(x + dt / 2 * k2[0], y + dt / 2 * k2[1], t + dt / 2)
        k4 = velocity(x + dt * k3[0], y + dt * k3[1], t + dt)
        x = x + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y = y + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return np.clip(x, 0, width), np.clip(y, 0, height)


def _fill(values: np.ndarray, axes: tuple[int, int]) -> np.ndarray:
    """Values at the patch corners, linear at every pixel centre along `axes` in turn, in the
    arithmetic of SciPy's linear B-spline at knots k: (0 + v_k (k + 1 - t)) + v_k+1 (t - k).
    Summing from 0 as SciPy does keeps its +0 where a corner is -0."""
    for axis in axes:
        at = (np.arange(PATCH * (values.shape[axis] - 1)) + 0.5) / PATCH
        knot = at.astype(np.intp)
        shape = [-1 if a == axis else 1 for a in range(values.ndim)]
        low, high = values.take(knot, axis), values.take(knot + 1, axis)
        values = (0.0 + low * (knot + 1 - at).reshape(shape)) + high * (at - knot).reshape(shape)
    return values


def radial_layout(
    size_hw: tuple[int, int], gaze: tuple[float, float], config: SensorConfig
) -> SampledLayout:
    """The foveated read at `gaze`: the patch corners flowed to the density (alpha 0: uniform).
    Raises if the map folds."""
    height, width = size_hw
    rows, cols = token_grid(size_hw, config.pixels)
    if config.alpha == 0:
        xs, ys = np.linspace(0.0, width, 2 * cols + 1), np.linspace(0.0, height, 2 * rows + 1)
        samples = sampled(Layout(size_hw, (rows, cols), gaze, False, xs, ys)).samples
    else:
        x, y = np.meshgrid(
            np.linspace(0.0, width, 2 * cols + 1), np.linspace(0.0, height, 2 * rows + 1)
        )
        flowed = _flow(x.ravel(), y.ravel(), size_hw, radial_density(size_hw, gaze, config))
        x, y = flowed[0].reshape(x.shape), flowed[1].reshape(x.shape)
        samples = np.stack([_fill(x, (0, 1)), _fill(y, (1, 0))])  # x across, y down last
        samples = np.clip(samples, 0.0, np.array([width, height], float)[:, None, None])
        by_row, by_col = np.gradient(samples, axis=(1, 2))
        if not (by_col[0] * by_row[1] - by_row[0] * by_col[1]).min() > 0:
            raise ValueError(f"the warp folds at alpha {config.alpha}, radius {config.radius}")
    return SampledLayout(size_hw, (rows, cols), gaze, True, samples)


def sensor_layout(
    size_hw: tuple[int, int], gaze: Sequence[float], fovea: bool, config: SensorConfig
) -> AnyLayout:
    """A frame read at `gaze`: the foveated warp, or the uniform lattice
    (which records the gaze)."""
    height, width = int(size_hw[0]), int(size_hw[1])
    gaze = (float(gaze[0]), float(gaze[1]))
    if fovea:
        return radial_layout((height, width), gaze, config)
    rows, cols = token_grid((height, width), config.pixels)
    xs = np.linspace(0.0, width, 2 * cols + 1)
    ys = np.linspace(0.0, height, 2 * rows + 1)
    return Layout((height, width), (rows, cols), gaze, False, xs, ys)


_WARP_GAZES = tuple((i / 10, j / 10) for i in range(11) for j in range(11))


def check_warp(config: SensorConfig, sizes: Iterable[tuple[int, int]]) -> None:
    """Raise ValueError at the first frame size and gaze of an 11 x 11 grid where the warp folds or
    cannot be laid out."""
    for size, gaze in itertools.product(sizes, _WARP_GAZES):
        try:
            sensor_layout(size, gaze, True, config)
        except ValueError as error:
            raise ValueError(f"at gaze {gaze} on {size}: {error}") from error


def _patchify(raster: Tensor, grid: tuple[int, int]) -> Tensor:
    """(3, 32 rows, 32 cols) -> (4 tokens, 3, 16, 16) in Qwen3-VL merge order."""
    rows, cols = grid
    patches = raster.reshape(3, rows, 2, PATCH, cols, 2, PATCH)
    return patches.permute(1, 4, 2, 5, 0, 3, 6).reshape(-1, 3, PATCH, PATCH)


def resize_frames(frames: Tensor, size_hw: tuple[int, int]) -> Tensor:
    """Direct bicubic stretch of uint8 NCHW images, preserving normalized coordinates."""
    if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != torch.uint8:
        raise ValueError("expected uint8 NCHW RGB images")
    if frames.shape[-2:] == size_hw:
        return frames
    return (
        F.interpolate(frames.float(), size=size_hw, mode="bicubic", align_corners=False)
        .round_()
        .clamp_(0, 255)
        .to(torch.uint8)
    )


def normalize(pixels: Tensor) -> Tensor:
    """0..255 values to Qwen3-VL's input range, exactly as its processor computes it
    (mean 0.5 and std 0.5 fused with the 1/255 rescale)."""
    return (pixels.float() - 127.5) / 127.5


def uniform_raster(frame: Tensor, layout: AnyLayout) -> Tensor:
    """The native read's raster: the whole (3, H, W) frame resized (bicubic, antialiased) to the
    token grid and rounded to uint8, the uniform view as Qwen3-VL's processor would receive it."""
    rows, cols = layout.grid
    size = (rows * UNIT, cols * UNIT)
    source = frame.float()[None]
    try:
        view = F.interpolate(
            source, size=size, mode="bicubic", align_corners=False, antialias=True
        )[0]
    except RuntimeError as error:
        if "shared memory" not in str(error):
            raise
        # the CUDA kernel cannot hold so wide a support: box-average by an integer factor first
        factor = max(1, int(min(source.shape[-2] / size[0], source.shape[-1] / size[1]) // 4))
        reduced = F.avg_pool2d(source, factor, ceil_mode=True)
        view = F.interpolate(
            reduced, size=size, mode="bicubic", align_corners=False, antialias=True
        )[0]
    return view.round().clamp(0, 255).to(torch.uint8)


def sample_jacobian(samples: np.ndarray) -> np.ndarray:
    """(32 rows, 32 cols, 2, 2) d(source x, y) / d(output column, row), source pixels per output
    pixel, differenced within each 16 x 16 patch: each patch at its own scale, as natively."""
    _, height, width = samples.shape
    blocks = samples.reshape(2, height // PATCH, PATCH, width // PATCH, PATCH)
    down, across = np.gradient(blocks, axis=(2, 4))
    jacobian = np.stack([across, down], -1).reshape(2, height, width, 2)
    return jacobian.transpose(1, 2, 0, 3)


# Calibrated against the native bicubic resize on 1080p frames: the level half an octave finer makes
# up for the taps' bilinear blur, and taps over 1.5 times the major axis's excess match its
# antialiasing.
LEVEL_BIAS = 0.5
TAP_SPAN = 1.5
_TAPS = np.linspace(-1.0, 1.0, 8)  # along the major axis, in half spans
_TAP_WEIGHTS = np.exp(-2 * _TAPS**2) / np.exp(-2 * _TAPS**2).sum()


def footprint(jacobian: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Major and minor axis (source pixels) and major-axis angle of each (.., 2, 2) footprint."""
    a, b, c, d = (jacobian[..., i, j] for i in (0, 1) for j in (0, 1))
    m00, m11, m01 = a * a + b * b, c * c + d * d, a * c + b * d  # J J^T
    major = np.sqrt((m00 + m11) / 2 + np.hypot((m00 - m11) / 2, m01))
    minor = np.abs(a * d - b * c) / np.maximum(major, 1e-12)
    return major, minor, 0.5 * np.arctan2(2 * m01, m00 - m11)


def raster_plan(layout: SampledLayout, device: torch.device) -> tuple:
    """`general_raster`'s work that depends on the layout only: each pixel's footprint ellipse
    (8 Gaussian taps along its major axis), the antialiased pyramid's depth and each pyramid
    level's share of every pixel (bilinear at log2(minor) - LEVEL_BIAS)."""
    x, y = layout.samples
    major, minor, angle = footprint(sample_jacobian(layout.samples))
    height, width = layout.size_hw
    major, minor = np.maximum(major, 1.0), np.maximum(minor, 1.0)
    level = np.maximum(np.log2(minor) - LEVEL_BIAS, 0.0).ravel()
    sizes = [(height, width)]
    while len(sizes) <= math.ceil(level.max()) and min(sizes[-1]) > 1:
        sizes.append(((sizes[-1][0] + 1) // 2, (sizes[-1][1] + 1) // 2))
    level = np.minimum(level, len(sizes) - 1)
    offsets = (TAP_SPAN / 2 * np.sqrt(np.maximum(major**2 - minor**2, 0.0)))[..., None] * _TAPS
    tap_x = x[..., None] + offsets * np.cos(angle)[..., None]
    tap_y = y[..., None] + offsets * np.sin(angle)[..., None]
    grid = np.stack([2 * tap_x / width - 1, 2 * tap_y / height - 1], -1).reshape(
        1, -1, len(_TAPS), 2
    )
    points = torch.from_numpy(grid).to(device, torch.float32)
    weights = torch.from_numpy(_TAP_WEIGHTS).to(device, torch.float32)
    shares = torch.from_numpy(1 - np.abs(level - np.arange(len(sizes))[:, None]))
    shares = shares.clamp_min(0.0).to(device, torch.float32)  # (levels, pixels)
    steps = []
    for index in range(len(sizes)):
        (keep,) = torch.nonzero(shares[index], as_tuple=True)
        if len(keep):
            steps.append((index, keep, points[:, keep], shares[index, keep]))
    return device, len(sizes), x.shape, points.shape[1], weights, steps


def planned_raster(frame: Tensor, plan: tuple) -> Tensor:
    """(3, *samples) float raster of a (3, H, W) frame through a layout's `raster_plan`."""
    _, levels, shape, count, weights, steps = plan
    pyramid = [frame.float()[None]]
    while len(pyramid) < levels:
        h, w = pyramid[-1].shape[-2:]
        size = ((h + 1) // 2, (w + 1) // 2)
        pyramid.append(
            F.interpolate(
                pyramid[-1], size=size, mode="bicubic", align_corners=False, antialias=True
            )
        )
    raster = torch.zeros(3, count, device=frame.device)
    for index, keep, points, shares in steps:
        taps = F.grid_sample(
            pyramid[index], points, mode="bilinear", padding_mode="border", align_corners=False
        )[0]
        raster[:, keep] += (taps @ weights) * shares
    return raster.reshape(3, *shape)


_PLANS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def general_raster(frame: Tensor, layout: SampledLayout) -> Tensor:
    """(3, 32 rows, 32 cols) float raster at the samples, continuous in them: each pixel through
    its own footprint (`raster_plan`, computed once per layout and device: both frames of a pair
    share it)."""
    plan = _PLANS.get(layout)
    if plan is None or plan[0] != frame.device:
        plan = _PLANS[layout] = raster_plan(layout, frame.device)
    return planned_raster(frame, plan)


def render(frame: Tensor, layout: AnyLayout) -> Tensor:
    """(patches, 3, 16, 16) normalized patches of a (3, H, W) uint8 frame, on its device: a uniform
    read is the native uint8 raster, a foveated one reads each pixel through its own footprint."""
    if not layout.fovea:
        return normalize(_patchify(uniform_raster(frame, layout), layout.grid))
    return normalize(_patchify(general_raster(frame, cast(SampledLayout, layout)), layout.grid))
