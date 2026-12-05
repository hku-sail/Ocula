"""Three-panel comparison renderer (Source+Gaze | Uniform | Ocula Foveated Warp) using PyAV,
Pillow, NumPy, and PyTorch only."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torch import Tensor

from ocula.models import geometry
from ocula.models.geometry import AnyLayout, SampledLayout, SensorConfig
from ocula.pipeline import GazeOutput, StepFixation, VideoRepresentation

_BG_COLOR = (16, 18, 24)
_HEADER_BG = (22, 26, 36)
_SUBBAR_BG = (28, 33, 45)
_TEXT_COLOR = (238, 241, 246)
_MUTED_TEXT = (176, 186, 204)
_GAZE_COLOR = (255, 88, 68)
_CIRCLE_COLOR = (255, 208, 72)
_RESET_BG = (220, 62, 54)
_GAP = 8
_HEADER_H = 36
_LABEL_H = 26


def _even(value: int, minimum: int = 2) -> int:
    value = max(minimum, int(value))
    return value - (value % 2)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _tensor_to_pil(tensor: Tensor) -> Image.Image:
    array = tensor.detach().cpu()
    if array.ndim == 4:
        array = array[0]
    if array.dtype != torch.uint8:
        array = array.round().clamp(0, 255).to(torch.uint8)
    return Image.fromarray(array.permute(1, 2, 0).numpy(), mode="RGB")


def _draw_source_panel(
    frame: Tensor,
    step: StepFixation,
    history: Sequence[tuple[float, float]],
    sensor: SensorConfig,
    size: tuple[int, int],
) -> Image.Image:
    width, height = size
    base = _tensor_to_pil(frame).resize(size, Image.Resampling.BILINEAR).convert("RGBA")
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    points = [
        (min(width - 1, max(0, int(x * width))), min(height - 1, max(0, int(y * height))))
        for x, y in (*history, step.fixation)
    ]
    if len(points) > 1:
        segments = len(points) - 1
        for idx in range(segments):
            frac = (idx + 1) / segments
            alpha = int(50 + 185 * frac)
            color = (255, int(185 - 95 * frac), 68, alpha)
            draw.line(
                [points[idx], points[idx + 1]], fill=color, width=max(2, round(1.5 + frac * 2))
            )
            px, py = points[idx]
            dot_r = max(2, round(2 + frac * 1.5))
            draw.ellipse((px - dot_r, py - dot_r, px + dot_r, py + dot_r), fill=color)

    cx, cy = points[-1]
    if step.fovea:
        src_h, src_w = frame.shape[-2:]
        scale = 2 * sensor.radius * math.sqrt(src_w * src_h / math.pi)
        rx, ry = scale * width / src_w, scale * height / src_h
        draw.ellipse(
            (cx - rx, cy - ry, cx + rx, cy + ry),
            outline=(*_CIRCLE_COLOR, 225),
            fill=(*_CIRCLE_COLOR, 28),
            width=2,
        )
    arm = max(8, round(min(width, height) * 0.045))
    draw.line([(cx - arm, cy), (cx + arm, cy)], fill=(*_GAZE_COLOR, 245), width=2)
    draw.line([(cx, cy - arm), (cx, cy + arm)], fill=(*_GAZE_COLOR, 245), width=2)
    draw.ellipse(
        (cx - 3, cy - 3, cx + 3, cy + 3), fill=(255, 255, 255, 255), outline=(*_GAZE_COLOR, 255)
    )

    if step.reset:
        font = _load_font(12)
        tag = "Center Reset"
        box = draw.textbbox((0, 0), tag, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
        pad_x, pad_y = 8, 4
        draw.rounded_rectangle(
            (8, 8, 8 + tw + 2 * pad_x, 8 + th + 2 * pad_y),
            radius=4,
            fill=(*_RESET_BG, 225),
        )
        draw.text((8 + pad_x, 8 + pad_y - box[1]), tag, fill=(255, 255, 255, 255), font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def _draw_uniform_panel(
    frame: Tensor,
    layout: AnyLayout,
    size: tuple[int, int],
    *,
    show_grid: bool,
) -> Image.Image:
    width, height = size
    raster = geometry.uniform_raster(frame, layout)
    image = _tensor_to_pil(raster).resize(size, Image.Resampling.NEAREST).convert("RGBA")
    if show_grid:
        overlay = Image.new("RGBA", size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        rows, cols = layout.grid
        for col in range(1, 2 * cols):
            x = math.ceil(col * width / (2 * cols) - 0.5)
            draw.line([(x, 0), (x, height - 1)], fill=(255, 255, 255, 55), width=1)
        for row in range(1, 2 * rows):
            y = math.ceil(row * height / (2 * rows) - 0.5)
            draw.line([(0, y), (width - 1, y)], fill=(255, 255, 255, 55), width=1)
        image = Image.alpha_composite(image, overlay)
    return image.convert("RGB")


def _draw_warp_panel(
    frame: Tensor,
    layout: AnyLayout,
    size: tuple[int, int],
    *,
    show_boxes: bool,
) -> Image.Image:
    width, height = size
    if not layout.fovea:
        return _draw_uniform_panel(frame, layout, size, show_grid=show_boxes)
    sampled = layout if isinstance(layout, SampledLayout) else geometry.sampled(layout)
    raster = geometry.general_raster(frame, sampled)
    image = _tensor_to_pil(raster).resize(size, Image.Resampling.NEAREST).convert("RGBA")
    if show_boxes:
        overlay = Image.new("RGBA", size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        rows, cols = sampled.grid
        boxes = sampled.patch_boxes()
        areas = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-6)
        src_h, src_w = sampled.size_hw
        uniform_area = (src_h * src_w) / max(1, len(boxes))
        # patch_boxes() are source footprints in Qwen merge order. Colour the
        # corresponding output patch cells on the warped raster.
        density = (uniform_area / areas).reshape(rows, cols, 2, 2)
        density = density.transpose(0, 2, 1, 3).reshape(2 * rows, 2 * cols)
        strength = np.clip((density - 1) / max(density.max() - 1, 0.25), 0, 1)
        xs = np.ceil(np.arange(2 * cols + 1) * width / (2 * cols) - 0.5).astype(int)
        ys = np.ceil(np.arange(2 * rows + 1) * height / (2 * rows) - 0.5).astype(int)
        for (row, col), value in np.ndenumerate(strength):
            if xs[col] == xs[col + 1] or ys[row] == ys[row + 1]:
                continue
            color = (
                (
                    int(90 + 165 * value),
                    int(215 - 35 * value),
                    int(255 - 185 * value),
                    int(80 + 145 * value),
                )
                if value > 0.05
                else (220, 230, 245, 50)
            )
            draw.rectangle((xs[col], ys[row], xs[col + 1] - 1, ys[row + 1] - 1), outline=color)
        image = Image.alpha_composite(image, overlay)
    return image.convert("RGB")


def render_comparison_frame(
    frame: Tensor,
    layout: AnyLayout,
    step: StepFixation,
    history: Sequence[tuple[float, float]],
    sensor: SensorConfig,
    *,
    panel_width: int = 360,
    show_uniform_grid: bool = True,
    show_warp_boxes: bool = True,
    header_text: str | None = None,
) -> Image.Image:
    """Render one side-by-side 3-panel comparison frame (RGB PIL image with even dimensions)."""
    source = (frame[0] if frame.ndim == 4 else frame).detach().cpu()
    src_h, src_w = int(source.shape[-2]), int(source.shape[-1])
    pw = _even(panel_width, minimum=64)
    # Pillarbox exceptionally tall videos while keeping the three columns aligned.
    scale = min(pw / src_w, 2 * pw / src_h)
    ph = _even(round(scale * src_h))
    size = (max(1, round(scale * src_w)), ph)

    left = _draw_source_panel(source, step, history, sensor, size)
    middle = _draw_uniform_panel(source, layout, size, show_grid=show_uniform_grid)
    right = _draw_warp_panel(source, layout, size, show_boxes=show_warp_boxes)

    total_w = _even(3 * pw + 2 * _GAP)
    total_h = _even(_HEADER_H + _LABEL_H + ph)
    canvas = Image.new("RGB", (total_w, total_h), _BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    draw.rectangle((0, 0, total_w - 1, _HEADER_H - 1), fill=_HEADER_BG)
    draw.rectangle((0, _HEADER_H, total_w - 1, _HEADER_H + _LABEL_H - 1), fill=_SUBBAR_BG)

    header_font = _load_font(14)
    label_font = _load_font(12)
    info = header_text or (
        f"t = {step.time:05.2f}s  |  Episode {step.episode + 1}  |  Step {step.episode_step + 1}"
        f"  |  Gaze ({step.fixation[0]:.2f}, {step.fixation[1]:.2f})"
    )
    if step.reset and header_text is None:
        info += "  |  Center Reset"
    draw.text((12, 10), info, fill=_TEXT_COLOR, font=header_font)

    alpha_str = f"alpha={sensor.alpha:.2f}" if layout.fovea else "uniform"
    labels = (
        "Source + Learned Gaze",
        f"Uniform ({layout.patches} patches / {layout.tokens} tokens)",
        f"Ocula Foveated Warp ({layout.patches} patches / {layout.tokens} tokens, {alpha_str})",
    )
    for col, (panel, title) in enumerate(zip((left, middle, right), labels, strict=True)):
        x0 = col * (pw + _GAP)
        draw.text((x0 + 8, _HEADER_H + 6), title, fill=_MUTED_TEXT, font=label_font)
        canvas.paste(panel, (x0 + (pw - panel.width) // 2, _HEADER_H + _LABEL_H))
    return canvas


def render_comparison_frames(
    source: VideoRepresentation | GazeOutput,
    *,
    panel_width: int = 360,
    trail_length: int = 12,
    show_uniform_grid: bool = True,
    show_warp_boxes: bool = True,
) -> list[Image.Image]:
    """Render every observed step of a VideoRepresentation or GazeOutput as 3-panel frames."""
    rep = source.representation if isinstance(source, GazeOutput) else source
    if rep.observations and not rep.frames:
        raise ValueError(
            "representation keeps no source frames to visualize; observe the video with "
            "observe(..., keep_frames=True)"
        )
    if not rep.observations or len(rep.observations) != len(rep.frames):
        raise ValueError("representation has no visual observations or frames to visualize")
    rendered: list[Image.Image] = []
    history: list[tuple[float, float]] = []
    for frame, obs, step in zip(rep.frames, rep.observations, rep.fixations, strict=True):
        if step.reset:
            history.clear()
        rendered.append(
            render_comparison_frame(
                frame,
                obs.layout,
                step,
                history[-trail_length:] if trail_length > 0 else (),
                rep.sensor,
                panel_width=panel_width,
                show_uniform_grid=show_uniform_grid,
                show_warp_boxes=show_warp_boxes,
            )
        )
        history.append(step.fixation)
    return rendered


def save_mp4(
    frames: Sequence[Image.Image], path: Path | str, *, fps: float = 4.0, crf: int = 20
) -> Path:
    """Write RGB PIL frames to an H.264 (yuv420p) MP4 using PyAV."""
    if not frames:
        raise ValueError("frames must be non-empty")
    if fps <= 0:
        raise ValueError("fps must be positive")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    width, height = frames[0].size
    pad = (0, 0, width % 2, height % 2)
    rate = Fraction.from_float(float(fps)).limit_denominator(1000)
    with av.open(str(out), mode="w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width = width + pad[2]
        stream.height = height + pad[3]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(crf), "preset": "medium"}
        for img in frames:
            rgb = img.convert("RGB")
            if rgb.size != (width, height):
                rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
            if pad[2] or pad[3]:
                rgb = ImageOps.expand(rgb, border=pad)
            frame = av.VideoFrame.from_ndarray(np.asarray(rgb, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return out


def save_gif(
    frames: Sequence[Image.Image], path: Path | str, *, fps: float = 4.0, colors: int = 256
) -> Path:
    """Write RGB PIL frames to a looped adaptive-palette GIF using Pillow."""
    if not frames:
        raise ValueError("frames must be non-empty")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if not 2 <= colors <= 256:
        raise ValueError("colors must be between 2 and 256")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    paletted = [
        img.convert("RGB").quantize(
            colors=colors,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.FLOYDSTEINBERG,
        )
        for img in frames
    ]
    duration_ms = max(20, round(1000.0 / fps))
    paletted[0].save(
        out,
        format="GIF",
        save_all=True,
        append_images=paletted[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out


def _default_fps(stamps: Sequence[float]) -> float:
    if len(stamps) < 2:
        return 2.0
    gaps = np.diff(np.asarray(stamps, dtype=np.float64))
    positive = gaps[gaps > 0]
    if not len(positive):
        return 2.0
    return float(np.clip(1.0 / float(np.median(positive)), 1.0, 12.0))


def export_comparison(
    source: VideoRepresentation | GazeOutput,
    *,
    out_video: Path | str | None = None,
    out_gif: Path | str | None = None,
    fps: float | None = None,
    panel_width: int = 360,
    show_uniform_grid: bool = True,
    show_warp_boxes: bool = True,
) -> list[Image.Image]:
    """Render 3-panel comparison frames and optionally export H.264 MP4 and/or adaptive GIF."""
    rep = source.representation if isinstance(source, GazeOutput) else source
    frames = render_comparison_frames(
        rep,
        panel_width=panel_width,
        show_uniform_grid=show_uniform_grid,
        show_warp_boxes=show_warp_boxes,
    )
    rate = _default_fps(rep.stamps) if fps is None else fps
    if out_video is not None:
        save_mp4(frames, out_video, fps=rate)
    if out_gif is not None:
        save_gif(frames, out_gif, fps=rate)
    return frames
