"""Strictly causal frame-packet construction for offline multimodal gaze teacher labeling.

For each target decision on a manifest's 0.3 s observation clock, this module decodes ONLY
historical source frames at or before `current_time_seconds` (never any frame with
`pts > current_time_seconds`), scales history frames to long side <= 768 px, renders the
16,384-pixel uniform coarse reference of the latest history frame, and emits metadata matching
`configs/teacher/request.example.json`.
"""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from PIL import Image

from ocula.data.acquisition import reader_clock, resolve_media
from ocula.data.source_clock import decode_sequence

PROTOCOL_NAME = "ocula_ranked_gaze"
OBSERVATION_TYPE = "full_frame_history_with_uniform_budget_reference"
COORDINATE_SYSTEM = "full_source_frame_normalized_xy_top_left_origin"
CANDIDATE_SEPARATION = 0.15

DEFAULT_HISTORY_FRAMES = 3
DEFAULT_MAX_LONG_SIDE = 768
DEFAULT_COARSE_PIXELS = 16384
COARSE_PROFILE_ID = f"uniform_area_{DEFAULT_COARSE_PIXELS}_box_v1"


@dataclass(frozen=True)
class TeacherPacket:
    """One strictly causal teacher request packet (metadata + ordered PNG bytes)."""

    video: tuple[str, ...]
    parent: str
    target_index: int
    target_frame_id: int
    current_time_seconds: float
    target_time_seconds: float
    acquisition_mode: str
    metadata: dict[str, Any]
    images: tuple[bytes, ...]
    history_frame_ids: tuple[int, ...]


def decision_indices(
    clock: Sequence[dict[str, Any]],
    *,
    mode: str = "pair",
    min_history: int = DEFAULT_HISTORY_FRAMES,
) -> list[int]:
    """Return legal reader-clock indices to label under `mode` (`pair` or `single`).

    In `pair` mode (default), targets are native-pair first slots `2k + 2` that have at least
    `min_history` preceding frames (starting at index 4 when `min_history == 3`, matching
    `semantic_gaze.validate_semantic_labels`'s `clock[3:]` warmup requirement) and a real
    second frame `2k + 3` in the pair.
    """
    if mode not in ("pair", "single"):
        raise ValueError(f"unknown teacher labeling mode: {mode!r}; expected 'pair' or 'single'")
    if type(min_history) is not int or min_history < 1:
        raise ValueError("min_history must be a positive integer")
    count = len(clock)
    if mode == "single":
        return list(range(min_history, count))
    first_even = min_history if min_history % 2 == 0 else min_history + 1
    first_even = max(2, first_even)
    return list(range(first_even, max(first_even, count - 1), 2))


def resize_long_side(image: Image.Image, max_long_side: int = DEFAULT_MAX_LONG_SIDE) -> Image.Image:
    """Proportionally downscale `image` so `max(width, height) <= max_long_side` (no upscaling)."""
    if max_long_side < 1:
        raise ValueError("max_long_side must be positive")
    rgb = image.convert("RGB")
    width, height = rgb.size
    longest = max(width, height)
    if longest <= max_long_side:
        return rgb
    scale = max_long_side / longest
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return rgb.resize(new_size, resample=Image.Resampling.LANCZOS)


def coarse_reference_size(
    width: int, height: int, nominal_pixels: int = DEFAULT_COARSE_PIXELS
) -> tuple[int, int]:
    """Integer `(w, h)` preserving aspect ratio with `w * h <= nominal_pixels`."""
    if width < 1 or height < 1 or nominal_pixels < 1:
        raise ValueError("image dimensions and nominal_pixels must be positive")
    if width * height <= nominal_pixels:
        return width, height
    scale = math.sqrt(nominal_pixels / (width * height))
    out_w = max(1, round(width * scale))
    out_h = max(1, round(height * scale))
    aspect = width / height
    while out_w * out_h > nominal_pixels and (out_w > 1 or out_h > 1):
        cand_w = (out_w - 1, out_h) if out_w > 1 else None
        cand_h = (out_w, out_h - 1) if out_h > 1 else None
        if cand_w is None:
            assert cand_h is not None
            out_w, out_h = cand_h
        elif cand_h is None:
            out_w, out_h = cand_w
        else:
            err_w = abs((cand_w[0] / cand_w[1]) - aspect)
            err_h = abs((cand_h[0] / cand_h[1]) - aspect)
            out_w, out_h = cand_w if err_w <= err_h else cand_h
    return out_w, out_h


def render_coarse_reference(
    image: Image.Image, nominal_pixels: int = DEFAULT_COARSE_PIXELS
) -> Image.Image:
    """Render the uniform-budget coarse reference image using `PIL.Image.Resampling.BOX`."""
    rgb = image.convert("RGB")
    target_size = coarse_reference_size(rgb.width, rgb.height, nominal_pixels)
    if target_size == rgb.size:
        return rgb
    return rgb.resize(target_size, resample=Image.Resampling.BOX)


def encode_png_rgb8(image: Image.Image) -> bytes:
    """Encode an RGB Pillow image as deterministic PNG bytes."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def build_decision_packet(
    entry: dict[str, Any],
    target_index: int,
    *,
    mode: str = "pair",
    history_frames: int = DEFAULT_HISTORY_FRAMES,
    max_long_side: int = DEFAULT_MAX_LONG_SIDE,
    coarse_pixels: int = DEFAULT_COARSE_PIXELS,
    media_root: Path | str | None = None,
    decoded_cache: dict[int, Image.Image] | None = None,
    decode_threads: int = 1,
) -> TeacherPacket:
    """Construct one strictly causal teacher packet for `clock[target_index]`.

    Raises AssertionError / ValueError if any selected history frame has `pts > current_time_seconds`
    or if a future frame is ever requested from the video decoder.
    """
    if mode not in ("pair", "single"):
        raise ValueError(f"unknown teacher labeling mode: {mode!r}")
    if type(history_frames) is not int or not 1 <= history_frames <= 3:
        raise ValueError("history_frames must be between 1 and 3")
    if decode_threads < 1:
        raise ValueError("decode_threads must be positive")

    clock = reader_clock(entry)
    if not 1 <= target_index < len(clock):
        raise ValueError(f"target_index {target_index} out of range for clock of len {len(clock)}")

    if mode == "pair" and (target_index % 2 or target_index + 1 >= len(clock)):
        raise ValueError("pair target must be the first slot of two real frames")
    current_row = clock[target_index - 1]
    target_row = clock[target_index]
    current_time = float(current_row["pts"])
    target_time = float(target_row["pts"])
    if not (
        math.isfinite(current_time) and math.isfinite(target_time) and current_time < target_time
    ):
        raise ValueError(
            f"non-increasing causal boundary: current={current_time} >= target={target_time}"
        )

    start = max(0, target_index - history_frames)
    history_rows = list(clock[start:target_index])
    # Hard causal guard: history frames must never cross current_time_seconds.
    if not history_rows:
        raise ValueError("causal packet requires at least one history frame")
    if any(
        not math.isfinite(row["pts"]) or float(row["pts"]) > current_time for row in history_rows
    ):
        raise AssertionError("causal violation: attempted to include frame with pts > current_time")
    if float(history_rows[-1]["pts"]) != current_time:
        raise AssertionError("latest history frame must equal current_time_seconds")
    if any(
        not (float(a["pts"]) < float(b["pts"]) and a["frame_index"] < b["frame_index"])
        for a, b in pairwise(history_rows)
    ):
        raise ValueError("history frames must be chronological")
    if any(int(row["frame_index"]) >= int(target_row["frame_index"]) for row in history_rows):
        raise AssertionError("causal violation: history frame_index reaches or passes target")

    cache = decoded_cache if decoded_cache is not None else {}
    missing_rows = [row for row in history_rows if int(row["frame_index"]) not in cache]
    if missing_rows:
        # Assert right before video decoding that zero future frames are requested.
        if any(float(row["pts"]) > current_time for row in missing_rows):
            raise AssertionError("causal violation: future frame requested from decoder")
        media = resolve_media(entry["source_contract"]["media"], media_root)
        decoded = decode_sequence(media, missing_rows, threads=decode_threads)
        for row in missing_rows:
            fid = int(row["frame_index"])
            cache[fid] = decoded[fid].convert("RGB")

    history_images = [cache[int(row["frame_index"])] for row in history_rows]
    latest_source = history_images[-1]
    scaled_history = [resize_long_side(img, max_long_side) for img in history_images]
    coarse_image = render_coarse_reference(latest_source, coarse_pixels)

    if mode == "pair":
        acquisition_mode = "single_and_pair"
        second_row = clock[target_index + 1]
        if not (
            math.isfinite(second_row["pts"])
            and float(second_row["pts"]) > target_time
            and second_row["frame_index"] > target_row["frame_index"]
        ):
            raise ValueError("pair frames must be chronological")
        planned_frames = [
            dict(frame_id=int(target_row["frame_index"]), time_seconds=target_time),
            dict(frame_id=int(second_row["frame_index"]), time_seconds=float(second_row["pts"])),
        ]
    else:
        acquisition_mode = "single_only"
        planned_frames = [dict(frame_id=int(target_row["frame_index"]), time_seconds=target_time)]

    metadata = {
        "protocol": PROTOCOL_NAME,
        "observation_type": OBSERVATION_TYPE,
        "current_time_seconds": current_time,
        "planned_horizon_seconds": round(target_time - current_time, 6),
        "target_time_seconds": target_time,
        "coordinate_system": COORDINATE_SYSTEM,
        "candidate_separation": CANDIDATE_SEPARATION,
        "planned_acquisition": {
            "mode": acquisition_mode,
            "frames": planned_frames,
        },
        "frames": [
            {
                "frame_id": int(row["frame_index"]),
                "time_seconds": float(row["pts"]),
                "image_index": idx,
            }
            for idx, row in enumerate(history_rows)
        ],
        "coarse_reference": {
            "role": "teacher_only_uniform_budget_reference",
            "profile_id": f"uniform_area_{coarse_pixels}_box_v1",
            "frame_id": int(current_row["frame_index"]),
            "time_seconds": current_time,
            "image_index": len(history_rows),
            "source_width": int(latest_source.width),
            "source_height": int(latest_source.height),
            "width": int(coarse_image.width),
            "height": int(coarse_image.height),
            "nominal_pixel_budget": int(coarse_pixels),
            "resize": "PIL.Image.Resampling.BOX",
            "aspect_policy": "preserve_with_integer_rounding",
            "encoding": "png_rgb8",
        },
    }

    png_bytes = tuple(encode_png_rgb8(img) for img in (*scaled_history, coarse_image))
    return TeacherPacket(
        video=tuple(entry["video"]),
        parent=str(entry["parent"]),
        target_index=target_index,
        target_frame_id=int(target_row["frame_index"]),
        current_time_seconds=current_time,
        target_time_seconds=target_time,
        acquisition_mode=acquisition_mode,
        metadata=metadata,
        images=png_bytes,
        history_frame_ids=tuple(int(row["frame_index"]) for row in history_rows),
    )
