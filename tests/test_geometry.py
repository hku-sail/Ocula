"""The foveated sensor: the uniform lattice, the radial warp and their reads."""

import itertools
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.interpolate import make_interp_spline

from ocula.models import geometry
from ocula.models.geometry import (
    PATCH,
    UNIT,
    Layout,
    SampledLayout,
    SensorConfig,
    check_warp,
    lattice_twin,
    normalize,
    radial_density,
    render,
    sampled,
    sensor_layout,
    token_grid,
    uniform_raster,
)

SIZES = [(1080, 1920), (360, 640), (640, 360), (1408, 1408), (481, 853)]  # (height, width)
GAZES = [(0.5, 0.5), (0.2, 0.7), (0.02, 0.97), (1.0, 0.0)]
SENSOR = SensorConfig(pixels=16384, alpha=0.43, radius=0.10)
# sum over GAZES of the samples weighted by their index, from the reference implementation
REFERENCE = {
    ((1080, 1920), 8192, 0.26): 369889944961.8105,
    ((1080, 1920), 8192, 0.43): 369071905725.12085,
    ((1080, 1920), 32768, 0.26): 5912090521069.088,
    ((1080, 1920), 32768, 0.43): 5898771149714.27,
    ((640, 360), 8192, 0.26): 168823592353.6165,
    ((640, 360), 8192, 0.43): 169688982334.2431,
    ((640, 360), 32768, 0.26): 2699967909097.5674,
    ((640, 360), 32768, 0.43): 2713221111143.9453,
    ((481, 853), 8192, 0.26): 164600871402.73007,
    ((481, 853), 8192, 0.43): 164239915378.03055,
    ((481, 853), 32768, 0.26): 2630880759845.3896,
    ((481, 853), 32768, 0.43): 2625001633166.4917,
}


def warp(size, gaze, **options) -> SampledLayout:
    read = sensor_layout(size, gaze, True, replace(SENSOR, **options))
    assert isinstance(read, SampledLayout)
    return read


def unit_jacobian(read: SampledLayout) -> np.ndarray:
    """(32 rows, 32 cols, 2, 2) d(source x, y) / d(uniform source x, y): central differences
    of the samples over the raster, in the uniform read's pitches."""
    (rows, cols), (height, width) = read.grid, read.size_hw
    across = np.gradient(read.samples, axis=2) * (UNIT * cols / width)
    down = np.gradient(read.samples, axis=1) * (UNIT * rows / height)
    return np.stack([across, down], -1).transpose(1, 2, 0, 3)


def smooth_frame(size, seed=0) -> torch.Tensor:
    """Smooth noise: random values on a coarse grid resized up, as uint8."""
    coarse = torch.rand(
        1, 3, size[0] // 12, size[1] // 12, generator=torch.Generator().manual_seed(seed)
    )
    fine = F.interpolate(coarse * 255, size=size, mode="bicubic", align_corners=False)[0]
    return fine.round().clamp(0, 255).to(torch.uint8)


def ramp(height: int, width: int) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    return (
        torch.stack([xs * 255 / (width - 1), ys * 255 / (height - 1), 0 * xs])
        .round()
        .to(torch.uint8)
    )


@pytest.mark.parametrize(
    "size, pixels, grid",
    [
        ((1080, 1920), 65536, (6, 11)),
        ((1080, 1920), 32768, (4, 8)),
        ((640, 360), 32768, (8, 4)),
        ((1408, 1408), 32768, (6, 6)),
        ((481, 853), 8192, (2, 4)),
    ],
)
def test_the_token_grid_keeps_the_aspect_at_about_the_budget(size, pixels, grid):
    assert token_grid(size, pixels) == grid


def test_the_uniform_layout_is_the_native_lattice_in_merge_order():
    layout = sensor_layout((720, 1280), (0.3, 0.3), False, SensorConfig(pixels=65536))
    rows, cols = layout.grid
    assert isinstance(layout, Layout) and not layout.fovea and layout.gaze == (0.3, 0.3)
    w, h = 1280 / (2 * cols), 720 / (2 * rows)
    np.testing.assert_allclose(
        layout.patch_boxes()[:5],
        [
            [0, 0, w, h],
            [w, 0, 2 * w, h],
            [0, h, w, 2 * h],
            [w, h, 2 * w, 2 * h],
            [2 * w, 0, 3 * w, h],
        ],
    )
    centres = layout.patch_centres()
    q = np.stack([2 * rows * centres[:, 1] - 0.5, 2 * cols * centres[:, 0] - 0.5], -1)
    np.testing.assert_allclose(q, np.round(q), atol=1e-9)  # integer native patch positions
    np.testing.assert_allclose(layout.token_extents(), [[1 / cols, 1 / rows]] * layout.tokens)


def test_the_uniform_read_is_the_native_antialiased_resize_in_merge_order():
    frame = torch.randint(
        0, 256, (3, 200, 330), dtype=torch.uint8, generator=torch.Generator().manual_seed(4)
    )
    layout = sensor_layout((200, 330), (0.5, 0.5), False, SensorConfig(pixels=16384))
    raster = uniform_raster(frame, layout)
    rows, cols = layout.grid
    native = F.interpolate(
        frame.float()[None],
        size=(rows * UNIT, cols * UNIT),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )[0]
    assert torch.equal(raster, native.round().clamp(0, 255).to(torch.uint8))
    patches = render(frame, layout)
    assert patches.shape == (layout.patches, 3, PATCH, PATCH)
    token = normalize(raster[:, : 2 * PATCH, : 2 * PATCH])
    for k, (r, c) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        torch.testing.assert_close(
            patches[k],
            token[:, r * PATCH : (r + 1) * PATCH, c * PATCH : (c + 1) * PATCH],
            rtol=0,
            atol=0,
        )


def test_invalid_sensors_are_rejected():
    for bad in (
        dict(alpha=1.0),
        dict(alpha=-0.1),
        dict(radius=0.0),
        dict(radius=float("nan")),
        dict(pixels=512),
    ):
        with pytest.raises(ValueError):
            SensorConfig(**bad)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("pixels", [8192, 32768])
@pytest.mark.parametrize("alpha", [0.05, 0.26, 0.43])
def test_warps_cover_the_frame_once(size, pixels, alpha):
    height, width = size
    for gaze in GAZES:
        read = warp(size, gaze, pixels=pixels, alpha=alpha)
        x, y = read.samples
        assert read.grid == token_grid(size, pixels) and read.fovea and read.gaze == gaze
        assert x.min() >= 0 and y.min() >= 0 and x.max() <= width and y.max() <= height
        det = np.linalg.det(unit_jacobian(read))
        assert det.min() > 0  # no fold
        assert det.mean() == pytest.approx(1.0, rel=0.01)  # the footprints add up to the frame


@pytest.mark.parametrize("key", list(REFERENCE))
def test_warps_match_the_reference_implementation(key):
    size, pixels, alpha = key
    total = 0.0
    for gaze in GAZES:
        samples = warp(size, gaze, pixels=pixels, alpha=alpha).samples.ravel()
        total += float(samples @ np.arange(1, len(samples) + 1))
    assert total == pytest.approx(REFERENCE[key], rel=1e-12)


@pytest.mark.parametrize("pixels", [8192, 32768])
def test_the_warp_does_not_fold_at_any_gaze(pixels):
    config = replace(SENSOR, pixels=pixels)
    check_warp(config, [(1080, 1920), (1920, 1080)])
    for gaze in itertools.product(np.linspace(0, 1, 11), repeat=2):
        assert np.linalg.det(unit_jacobian(warp((1080, 1920), gaze, pixels=pixels))).min() > 0


@pytest.mark.parametrize("gaze", [(0.5, 0.5), (0.2, 0.8), (0.0, 0.0), (1.0, 0.5)])
def test_the_samples_move_continuously_with_the_gaze(gaze):
    """Samples by the gaze follow it: a step of 1e-3 (2.2 source pixels on 1080p) moves them at
    most twice as far, and the motion is first order in the step."""
    base = warp((1080, 1920), gaze).samples
    shifts = []
    for eps in (1e-3, 1e-5):
        moved = tuple(g + eps if g < 1 else g - eps for g in gaze)
        shifts.append(np.abs(warp((1080, 1920), moved).samples - base).max())
    assert shifts[0] < 2 * 1e-3 * np.hypot(1080, 1920) and shifts[1] < shifts[0] / 50


def test_without_strength_a_warp_is_the_uniform_lattice():
    read = warp((480, 640), (0.3, 0.6), pixels=8192, alpha=0.0)
    uniform = sampled(sensor_layout((480, 640), (0.3, 0.6), False, replace(SENSOR, pixels=8192)))
    assert read.fovea
    np.testing.assert_array_equal(read.samples, uniform.samples)
    faint = warp((480, 640), (0.3, 0.6), pixels=8192, alpha=1e-6)
    assert np.abs(faint.samples - uniform.samples).max() < 1e-2


def test_a_centred_gaze_is_isotropic_on_a_square_frame_and_stretched_by_the_edges_otherwise():
    """The frame's edges pull a centred fovea wider along the long side: by 1.15 on 16:9 and
    1.07 on 4:3 at alpha 0.43, not at all on a square."""
    for size, bound in (((1408, 1408), 1.001), ((480, 640), 1.08), ((1080, 1920), 1.16)):
        for frame in (size, size[::-1]):
            read = warp(frame, (0.5, 0.5), pixels=32768)
            rows, cols = read.grid
            centre = unit_jacobian(read)[
                16 * rows - 1 : 16 * rows + 1, 16 * cols - 1 : 16 * cols + 1
            ]
            jacobian = centre.mean((0, 1))  # the four pixels around the gaze, mirror images
            stretch = jacobian[0, 0] / jacobian[1, 1]
            assert max(stretch, 1 / stretch) < bound
            assert (stretch < 1) == (frame[1] > frame[0]) or frame[0] == frame[1]
            assert np.abs(jacobian[[0, 1], [1, 0]]).max() < 1e-9


def test_the_density_at_the_gaze_is_held_at_its_centred_value():
    size, height, width = (1080, 1920), 1080, 1920
    centred = radial_density(size, (0.5, 0.5), SENSOR)(np.array(960.0), np.array(540.0))
    for gaze in ((0.2, 0.2), (0.05, 0.05), (0.0, 1.0)):
        rho = radial_density(size, gaze, SENSOR)
        assert rho(np.array(gaze[0] * width), np.array(gaze[1] * height)) == pytest.approx(
            centred, rel=1e-12
        )
        read = warp(size, gaze, pixels=32768)
        near = np.hypot(read.samples[0] - gaze[0] * width, read.samples[1] - gaze[1] * height)
        assert (
            1 / np.linalg.det(unit_jacobian(read)).flat[np.argmin(near)] > 3
        )  # magnified at the gaze


def test_a_fovea_as_wide_as_the_frame_is_refused():
    with pytest.raises(ValueError, match="narrower than the frame"):
        warp((480, 640), (0.5, 0.5), radius=1e4)


def test_a_map_that_folds_raises_and_the_warp_check_names_where(monkeypatch):
    monkeypatch.setattr(geometry, "_flow", lambda x, y, size_hw, density: (size_hw[1] - x, y))
    with pytest.raises(ValueError, match="folds"):  # a mirror image
        warp((1080, 1920), (0.0, 0.0))
    with pytest.raises(ValueError, match=r"at gaze \(0.0, 0.0\) on \(360, 640\)"):
        check_warp(SENSOR, [(360, 640)])
    fill = geometry._fill
    monkeypatch.undo()
    monkeypatch.setattr(geometry, "_fill", lambda values, axes: np.nan * fill(values, axes))
    with pytest.raises(ValueError, match="folds"):
        warp((1080, 1920), (0.5, 0.5))


def test_a_warp_reads_each_patch_bilinearly_between_its_corners():
    blocks = warp((480, 640), (0.3, 0.6)).samples
    blocks = blocks.reshape(2, -1, PATCH, blocks.shape[2] // PATCH, PATCH)
    for axis in (2, 4):  # each row and column of a patch's samples lies on a line
        assert np.abs(np.diff(blocks, n=2, axis=axis)).max() < 1e-9


def test_a_sampled_layout_keeps_read_only_samples():
    read = warp((480, 640), (0.3, 0.6))
    with pytest.raises(ValueError, match="read-only"):
        read.samples[0, 0, 0] = 1.0
    # the encoder, the predictor and the Reader share one copy of the centres and boxes
    for shared in (read.patch_boxes(), read.patch_centres()):
        with pytest.raises(ValueError, match="read-only"):
            shared[0, 0] = 1.0


def test_the_fill_is_scipys_linear_spline_bit_for_bit():
    rng = np.random.default_rng(0)
    for _ in range(200):
        corners = rng.normal(0, 100, rng.integers(2, 9, 2))
        corners[rng.random(corners.shape) < 0.2] = -0.0  # 0 + (-0) is +0
        for axes in ((0, 1), (1, 0)):
            expected = corners
            for axis in axes:
                at = (np.arange(PATCH * (expected.shape[axis] - 1)) + 0.5) / PATCH
                knots = np.arange(expected.shape[axis])
                expected = make_interp_spline(knots, expected, k=1, axis=axis)(at)
            assert geometry._fill(corners, axes).tobytes() == expected.tobytes()


def test_a_sampled_lattice_keeps_its_rectangles():
    lattice = sensor_layout((480, 854), (0.3, 0.6), False, SENSOR)
    read = sampled(lattice)
    assert read.patches == lattice.patches and not read.fovea
    np.testing.assert_allclose(read.patch_boxes(), lattice.patch_boxes(), atol=1e-9)
    for name in ("patch_centres", "token_centres", "token_extents"):
        np.testing.assert_allclose(getattr(read, name)(), getattr(lattice, name)(), atol=1e-12)


def test_the_lattice_twin_keeps_the_grid_and_flags_but_places_patches_uniformly():
    read = warp((480, 854), (0.3, 0.6))
    twin = lattice_twin(read)
    native = sensor_layout((480, 854), (0.3, 0.6), False, SENSOR)
    assert (
        isinstance(twin, Layout)
        and twin.fovea
        and twin.gaze == read.gaze
        and twin.grid == read.grid
    )
    np.testing.assert_allclose(twin.patch_boxes(), native.patch_boxes())


@pytest.mark.parametrize("degrees", [30, 45, -45])
def test_the_general_renderer_averages_along_a_rotated_footprints_major_axis(degrees):
    """3 source pixels per output pixel along a rotated axis and 1 across it: a 4-pixel grating
    along that axis is averaged away, one across it passes."""
    theta = math.radians(degrees)
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    offsets = np.mgrid[:64, :64][::-1] + 0.5 - 32  # (column, row) from the centre
    samples = 256 + np.einsum("ij,jrc->irc", rotation @ np.diag([3.0, 1.0]), offsets)
    read = SampledLayout((512, 512), (2, 2), (0.5, 0.5), True, samples)
    ys, xs = torch.meshgrid(torch.arange(512) + 0.5, torch.arange(512) + 0.5, indexing="ij")
    spread = {}
    for axis, (u, v) in zip(("major", "minor"), rotation.T):
        grating = 127.5 + 120 * torch.sin((float(u) * xs + float(v) * ys) * math.pi / 2)
        spread[axis] = float(render(grating.round().to(torch.uint8).expand(3, -1, -1), read).std())
    assert spread["major"] < 0.4 * spread["minor"]


def test_a_warp_samples_each_patch_where_it_lies():
    height, width = 360, 640
    read = warp((height, width), (0.35, 0.55))
    observed = ((render(ramp(height, width), read) + 1) * 127.5).mean((2, 3))  # (patches, 3)
    centres = read.patch_centres() * (width, height)  # source pixel j's centre is j + 0.5
    expected = (centres - 0.5) * 255 / np.array([width - 1, height - 1])
    boxes = read.patch_boxes()
    inside = (boxes[:, :2].min(1) > 8) & (boxes[:, 2] < width - 8) & (boxes[:, 3] < height - 8)
    assert inside.sum() > 10
    assert np.abs(observed[:, :2].numpy() - expected)[inside].max() < 1.5


def test_the_general_raster_moves_continuously_with_the_gaze():
    frame = smooth_frame((360, 640))

    def patches(x):
        return render(frame, warp((360, 640), (x, 0.55)))

    base = patches(0.4)
    assert torch.equal(base, patches(0.4))
    change = {eps: float((patches(0.4 + eps) - base).abs().max()) for eps in (1e-3, 1e-4, 1e-6)}
    assert change[1e-4] < change[1e-3] / 5 and change[1e-6] < change[1e-4] / 50  # no jumps


def test_uniform_raster_falls_back_to_a_box_prefilter_when_the_kernel_runs_out_of_shared_memory(
    monkeypatch,
):
    frame = torch.randint(
        0, 256, (3, 1080, 1920), dtype=torch.uint8, generator=torch.Generator().manual_seed(0)
    )
    layout = sensor_layout((1080, 1920), (0.5, 0.5), False, SensorConfig(pixels=2048))
    exact = uniform_raster(frame, layout)
    calls = []
    original = F.interpolate

    def flaky(source, *args, **kwargs):
        calls.append(tuple(source.shape[-2:]))
        if len(calls) == 1:
            raise RuntimeError("Too much shared memory required: 66620 vs 49152")
        return original(source, *args, **kwargs)

    monkeypatch.setattr(geometry.F, "interpolate", flaky)
    fallback = uniform_raster(frame, layout)
    assert fallback.shape == exact.shape and fallback.dtype == torch.uint8
    assert calls[1][0] < 1080 and calls[1][1] < 1920  # the retry reads the box-averaged frame
    assert (fallback.float() - exact.float()).abs().mean() < 3.0
