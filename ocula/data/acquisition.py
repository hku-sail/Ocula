"""Acquisition manifests: fixed-clock frame plans over original video PTS.

A plan selects source frames on a 0.3 s observation clock. The reader reads every one of them
(the shared observation clock) or every `reader_stride`-th (the reader clock, 1.2 s at stride 4).
Manifests are frozen and content-hashed by the tools that build them.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ocula.data.source_clock import decode_sequence, inspect_video, select_frames

SCHEMA = "fixed_source_acquisition_v1"
MANIFEST_SCHEMA = "acquisition_manifest_v1"
LEGACY_TEMPORAL_PROTOCOL = "fixed_recording_clock_last_source_frame_v1"
TEMPORAL_PROTOCOL = "fixed_recording_decimal_clock_last_source_frame_v2"
SUPPORTED_TEMPORAL_PROTOCOLS = {LEGACY_TEMPORAL_PROTOCOL, TEMPORAL_PROTOCOL}


def resolve_media_path(path: Path | str, media_root: Path | str | None = None) -> Path:
    """Resolve a relative media path via media_root -> OCULA_MEDIA_ROOT -> CWD (if present) ->
    data/media; absolute paths are returned unchanged."""
    raw = Path(path)
    if raw.is_absolute():
        return raw
    if media_root is not None and str(media_root):
        return Path(media_root) / raw
    env_root = os.environ.get("OCULA_MEDIA_ROOT")
    if env_root:
        return Path(env_root) / raw
    if raw.exists():
        return raw
    return Path("data/media") / raw


def resolve_media(media: dict, media_root: Path | str | None = None) -> dict:
    """Return a copy of `media` with relative `video_path` / `media_container` resolved."""
    resolved = dict(media)
    for key in ("media_container", "video_path"):
        value = resolved.get(key)
        if value:
            raw = str(value)
            if not Path(raw).is_absolute():
                resolved[key] = str(resolve_media_path(raw, media_root))
    return resolved


def media_identity(media: dict) -> dict:
    """The source file's path, size and modification time; any change invalidates a plan."""
    path = Path(media.get("media_container", media.get("video_path", "")))
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def contract_hash(value: Any) -> str:
    """The SHA-256 of `value`'s canonical JSON (sorted keys, no NaN)."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


@dataclass(frozen=True)
class AcquisitionConfig:
    """The fixed acquisition clock (seconds) and its capacity limits."""

    observation_dt: float = 0.3
    reader_stride: int = 1
    max_observations: int = 256
    max_reader_frames: int = 256
    max_frame_age: float = 0.1
    phase_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.observation_dt) or self.observation_dt <= 0:
            raise ValueError("observation_dt must be finite and positive")
        if not math.isfinite(self.max_frame_age) or self.max_frame_age < 0:
            raise ValueError("max_frame_age must be finite and nonnegative")
        if not math.isfinite(self.phase_seconds):
            raise ValueError("phase_seconds must be finite")
        for name in ("reader_stride", "max_observations", "max_reader_frames"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_observations < 2:
            raise ValueError("max_observations must allow two observations")


def clock_tick_time(tick: int, config: AcquisitionConfig) -> float:
    """Canonical decimal clock; e.g. tick 6 at 0.3 s is float(Decimal('1.8'))."""
    return float(Decimal(str(config.phase_seconds)) + tick * Decimal(str(config.observation_dt)))


def clock_tick_bounds(
    first_pts: float, last_pts: float, config: AcquisitionConfig
) -> tuple[int, int]:
    """Integer ticks with strict float requests inside the legal source interval.

    Decimal arithmetic removes multiplication drift without accepting a source
    frame even one representable value after its request. Final float checks
    preserve that rule when converting the canonical decimal request to float.
    """
    origin, step = Decimal(str(config.phase_seconds)), Decimal(str(config.observation_dt))
    first = int(
        ((Decimal(str(first_pts)) - origin) / step).to_integral_value(rounding=ROUND_CEILING)
    )
    last = int(((Decimal(str(last_pts)) - origin) / step).to_integral_value(rounding=ROUND_FLOOR))
    for _ in range(4):
        if clock_tick_time(first, config) < first_pts:
            first += 1
        elif clock_tick_time(first - 1, config) >= first_pts:
            first -= 1
        else:
            break
    else:
        raise ValueError("source clock cannot resolve first legal tick")
    for _ in range(4):
        if clock_tick_time(last, config) > last_pts:
            last -= 1
        elif clock_tick_time(last + 1, config) <= last_pts:
            last += 1
        else:
            break
    else:
        raise ValueError("source clock cannot resolve last legal tick")
    return first, last


def _cadence(stamps: Sequence[float]) -> dict:
    gaps = np.diff(np.asarray(stamps, dtype=np.float64))
    return dict(
        count=len(stamps),
        first=float(stamps[0]),
        last=float(stamps[-1]),
        span_seconds=float(stamps[-1] - stamps[0]),
        dt_min=float(gaps.min()) if len(gaps) else None,
        dt_median=float(np.median(gaps)) if len(gaps) else None,
        dt_max=float(gaps.max()) if len(gaps) else None,
    )


def make_acquisition_plan(
    clock: dict, reference_plan: dict, config: AcquisitionConfig | None = None
) -> dict:
    """Select original frames on a recording-relative fixed clock.

    Every tick uses the last source frame at/before it. A stale source, duplicate
    source frame, or capacity overflow is rejected, never repaired by dropping
    ticks, stretching dt, inventing pixels, or shortening a QA reference window.
    """
    config = config or AcquisitionConfig()
    pts = np.asarray(clock["pts"], dtype=np.float64)
    if len(pts) < 2 or not np.isfinite(pts).all() or np.any(np.diff(pts) <= 0):
        raise ValueError("source PTS must be finite and strictly increasing")
    stop = int(reference_plan.get("frame_stop_exclusive", len(pts)))
    if not 0 < stop <= len(pts):
        raise ValueError("reference cut exceeds source frame count")
    start = max(0.0, float(reference_plan["legal_start_sec"]))
    end = float(reference_plan["legal_end_sec"])
    deadline = min(float(reference_plan.get("query_time_sec", end)), float(pts[stop - 1]))
    if not all(math.isfinite(x) for x in (start, end, deadline)) or not start < end:
        raise ValueError("invalid reference interval")
    native_dt = float(np.median(np.diff(pts)))
    if end > pts[stop - 1] + max(0.1, 2 * native_dt):
        raise ValueError("reference window extends past source media or official cut")
    legal = np.flatnonzero((pts[:stop] >= start) & (pts[:stop] < end) & (pts[:stop] <= deadline))
    if len(legal) < 2:
        raise ValueError("fewer than two legal source frames")
    # Align all sibling windows to the same source clock. Start at the first
    # legal source PTS so a tick cannot import a frame before the legal window.
    first_tick, last_tick = clock_tick_bounds(float(pts[legal[0]]), float(pts[legal[-1]]), config)
    ticks = list(range(first_tick, last_tick + 1))
    if len(ticks) < 2:
        raise ValueError("fewer than two fixed-clock observations")
    if len(ticks) > config.max_observations:
        raise ValueError(f"observation_capacity_exceeded:{len(ticks)}>{config.max_observations}")
    requested = [clock_tick_time(tick, config) for tick in ticks]
    selected = select_frames(pts.tolist(), requested, float(pts[legal[-1]]))
    if len(selected) != len(requested):
        raise ValueError("source_cadence_insufficient:multiple_ticks_use_one_frame")
    if any(row["frame_index"] not in legal for row in selected):
        raise ValueError("fixed-clock observation escapes reference interval")
    ages = [request - row["pts"] for request, row in zip(requested, selected, strict=True)]
    if max(ages) > config.max_frame_age + 1e-8:
        raise ValueError(f"source_frame_too_old:{max(ages):.6g}>{config.max_frame_age}")
    # Global tick modulo makes selection stable when a recording is chunked.
    reader_indices = [index for index, tick in enumerate(ticks) if tick % config.reader_stride == 0]
    if not reader_indices:
        raise ValueError("no_reader_tick_inside_reference")
    if len(reader_indices) > config.max_reader_frames:
        raise ValueError(
            f"reader_capacity_exceeded:{len(reader_indices)}>{config.max_reader_frames}"
        )
    stamps = [row["pts"] for row in selected]
    reader_stamps = [stamps[index] for index in reader_indices]
    return dict(
        schema=SCHEMA,
        config=asdict(config),
        clock="source_pts_seconds",
        temporal_protocol=TEMPORAL_PROTOCOL,
        reference_scope="inherited_reference_window",
        legal_start_sec=start,
        legal_end_sec=end,
        query_time_sec=deadline,
        frame_stop_exclusive=stop,
        width=int(clock["width"]),
        height=int(clock["height"]),
        selected=selected,
        requested_times=requested,
        observation_ticks=ticks,
        reader_indices=reader_indices,
        reader_timestamps=reader_stamps,
        reader_frame_numbers=[selected[index]["frame_index"] for index in reader_indices],
        observation_cadence=_cadence(stamps),
        reader_cadence=_cadence(reader_stamps),
        max_source_frame_age_seconds=max(ages),
        acquisition_frames=len(selected),
        reader_frames=len(reader_indices),
        discarded_reader_frames=len(selected) - len(reader_indices),
        all_observations_chargeable=True,
        source_clock_sha256=contract_hash(pts.tolist()),
        reference_plan_sha256=contract_hash(reference_plan),
    )


def plan_episode_acquisition(
    episode: dict,
    config: AcquisitionConfig | None = None,
    *,
    clock: dict | None = None,
    allow_unlabeled: bool = False,
) -> dict:
    """Re-plan one indexed source episode; preserve labels and the original plan."""
    if "media" not in episode or "media_identity" not in episode:
        raise ValueError("original_source_media_required:cached_pixels_cannot_create_frames")
    if media_identity(episode["media"]) != episode["media_identity"]:
        raise ValueError("source media changed after validation")
    plan = make_acquisition_plan(clock or inspect_video(episode["media"]), episode["plan"], config)
    records = episode.get("records", [])
    if not records and not allow_unlabeled:
        raise ValueError(
            "acquisition episode requires question records; unlabeled video must be explicit"
        )
    for record in records:
        if "query_time_sec" in record and plan["selected"][-1]["pts"] > float(
            record["query_time_sec"]
        ):
            raise ValueError("acquisition exceeds a retained question deadline")
    source_contract = dict(
        media=episode["media"],
        media_identity=episode["media_identity"],
        reference_plan=episode["plan"],
        source_clock_sha256=plan["source_clock_sha256"],
    )
    entry = dict(
        schema=SCHEMA,
        source=episode["source"],
        video=[episode["source"], episode["video_id"]],
        parent=episode["parent"],
        source_contract=source_contract,
        source_contract_sha256=contract_hash(source_contract),
        plan=plan,
        records=records,
        question_uids=[row["question_uid"] for row in records],
    )
    if not records:
        entry["supervision"] = "unlabeled_video"
    entry["entry_sha256"] = contract_hash(entry)
    return entry


def validate_acquisition_entry(entry: dict, *, media_root: Path | str | None = None) -> None:
    """Check an entry's schema, both content hashes and that its source media is unchanged.

    Entries whose `media_identity` includes `mtime_ns` keep the exact `(path, bytes, mtime_ns)`
    check. Portable entries with `{"path": <rel_path>, "bytes": <int>}` verify path equality
    against `source_contract["media"]` and exact file size on the resolved media path.
    """
    if entry.get("schema") != SCHEMA:
        raise ValueError("unknown acquisition entry schema")
    if entry["plan"].get("temporal_protocol") not in SUPPORTED_TEMPORAL_PROTOCOLS:
        raise ValueError("unknown acquisition temporal protocol")
    body = {key: value for key, value in entry.items() if key != "entry_sha256"}
    if contract_hash(body) != entry.get("entry_sha256"):
        raise ValueError("acquisition entry changed after freezing")
    source = entry["source_contract"]
    if contract_hash(source) != entry["source_contract_sha256"]:
        raise ValueError("source contract hash mismatch")
    if "media_identity" not in source:
        raise ValueError("frozen source has no media identity")
    _checked_media(source, media_root)


def _checked_media(source: dict, media_root: Path | str | None) -> dict:
    """Resolve a source for decoding and check the frozen file identity when present."""
    media = source["media"]
    resolved = resolve_media(media, media_root)
    if "media_identity" not in source:
        return resolved
    identity = source["media_identity"]
    if not isinstance(identity, dict):
        raise ValueError("source media identity must be a mapping")
    raw_path = str(media.get("media_container", media.get("video_path", "")))
    resolved_path = Path(resolved.get("media_container", resolved.get("video_path", "")))
    if "mtime_ns" in identity:
        if media_root is None and Path(raw_path).is_absolute():
            if media_identity(media) != identity:
                raise ValueError("source media changed after acquisition planning")
        else:
            stat = resolved_path.stat()
            if dict(path=raw_path, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns) != identity:
                raise ValueError("source media changed after acquisition planning")
    else:
        if (
            set(identity) != {"path", "bytes"}
            or not isinstance(identity["path"], str)
            or type(identity["bytes"]) is not int
            or identity["bytes"] < 0
        ):
            raise ValueError("portable media_identity must contain path and integer bytes")
        if raw_path != identity["path"]:
            raise ValueError("source media path differs from media_identity")
        stat = resolved_path.stat()
        if stat.st_size != identity["bytes"]:
            raise ValueError("source media changed after acquisition planning")
    return resolved


def reader_clock(entry: dict) -> list[dict]:
    """The plan's selected rows at reader_indices."""
    plan = entry["plan"]
    return [plan["selected"][index] for index in plan["reader_indices"]]


@dataclass
class Clip:
    """The decoded frames of one entry, with their timestamps, frame numbers and questions."""

    frames: list[torch.Tensor]  # (3, H, W) uint8
    stamps: list[float]  # source PTS, seconds
    numbers: list[int]  # source frame indices
    records: list[dict]  # question records


def _decode(
    entry: dict, rows: list[dict], threads: int, *, media_root: Path | str | None = None
) -> Clip:
    media = _checked_media(entry["source_contract"], media_root)
    images = decode_sequence(media, rows, threads=threads)
    frames = [
        torch.from_numpy(np.asarray(images[row["frame_index"]]).transpose(2, 0, 1).copy())
        for row in rows
    ]
    return Clip(
        frames, [row["pts"] for row in rows], [row["frame_index"] for row in rows], entry["records"]
    )


def load_acquisition_entry(
    entry: dict, *, threads: int = 1, media_root: Path | str | None = None
) -> Clip:
    """Decode an entry's reader frames."""
    return _decode(entry, reader_clock(entry), threads, media_root=media_root)


def load_acquisition_window(
    entry: dict,
    first: int,
    count: int,
    *,
    threads: int = 1,
    media_root: Path | str | None = None,
) -> Clip:
    """Decode `count` consecutive reader frames from reader frame `first`, and no other: an
    episode cut from a long entry."""
    return _decode(
        entry, reader_clock(entry)[first : first + count], threads, media_root=media_root
    )


def load_acquisition_manifest(path: Path | str) -> dict:
    """Read a frozen manifest; each split alias shares its entry list with `splits`. FIT shares no
    parent video with an evaluation split (evaluation splits may overlap one another)."""
    manifest = json.loads(Path(path).read_text())
    for name, entries in manifest["splits"].items():
        manifest[name] = entries
    fit = {entry["parent"] for entry in manifest["splits"].get("fit", [])}
    held_out = {
        entry["parent"]
        for name, entries in manifest["splits"].items()
        if name != "fit"
        for entry in entries
    }
    if fit & held_out:
        raise ValueError(
            f"FIT shares parent videos with an evaluation split: {sorted(fit & held_out)[:5]}"
        )
    return manifest


def clock_contract(manifest: dict, expected: str = "reader") -> dict:
    """Validate and describe the one frame sequence shared by actor and reader.

    ``reader`` preserves the saved reader subset. ``observation`` requires a
    migrated stride-one manifest; it never silently changes the loaded frames.
    Actual intervals are source PTS gaps, rather than the nominal request dt.
    This checks the saved plan, without decoding or re-inspecting source media.
    """
    if expected not in ("reader", "observation"):
        raise ValueError("clock must be reader or observation")
    config = AcquisitionConfig(**manifest["config"])
    if expected == "observation" and config.reader_stride != 1:
        raise ValueError("observation clock requires a retimed reader_stride=1 manifest")
    if any(manifest.get(k) for k in ("truncated", "frames_truncated", "truncated_frames")):
        raise ValueError("a truncated source manifest cannot define the shared clock")
    gaps, splits = [], {}
    for name, entries in manifest["splits"].items():
        counts = []
        for entry in entries:
            plan = entry["plan"]
            if plan["config"] != manifest["config"]:
                raise ValueError("acquisition manifest mixes temporal contracts")
            if any(
                data.get(k)
                for data in (entry, plan)
                for k in ("truncated", "frames_truncated", "truncated_frames")
            ):
                raise ValueError("a truncated source entry cannot define the shared clock")
            selected, ticks = plan["selected"], plan["observation_ticks"]
            count = len(selected)
            if count < 2 or count != plan["acquisition_frames"] or count > config.max_observations:
                raise ValueError("observation count exceeds capacity or disagrees with the plan")
            if len(ticks) != count or ticks != list(range(ticks[0], ticks[0] + count)):
                raise ValueError("observation ticks are missing or truncated inside the plan")
            stamps = [row["pts"] for row in selected]
            numbers = [row["frame_index"] for row in selected]
            if (
                not all(math.isfinite(t) for t in stamps)
                or any(b <= a for a, b in itertools.pairwise(stamps))
                or any(b <= a for a, b in itertools.pairwise(numbers))
            ):
                raise ValueError("observation PTS and frame indices must strictly increase")
            requests = plan["requested_times"]
            if len(requests) != count or any(
                not math.isfinite(request)
                or not math.isclose(
                    request, clock_tick_time(tick, config), rel_tol=0.0, abs_tol=1e-8
                )
                for tick, request in zip(ticks, requests, strict=True)
            ):
                raise ValueError("requested times disagree with the nominal observation ticks")
            if len(requests) != count or any(
                stamp > request or request - stamp > config.max_frame_age + 1e-8
                for stamp, request in zip(stamps, requests, strict=True)
            ):
                raise ValueError("source observation is future or stale relative to its tick")
            if any(
                not plan["legal_start_sec"] <= t < plan["legal_end_sec"]
                or t > plan["query_time_sec"]
                for t in stamps
            ):
                raise ValueError("observation escapes its reference window or question deadline")
            reader = [i for i, tick in enumerate(ticks) if tick % config.reader_stride == 0]
            if not reader or reader != plan["reader_indices"]:
                raise ValueError("reader indices disagree with the declared clock")
            if len(reader) != plan["reader_frames"] or len(reader) > config.max_reader_frames:
                raise ValueError("reader count exceeds capacity or disagrees with the plan")
            values = [stamps[i] for i in reader]
            if (
                values != plan["reader_timestamps"]
                or [numbers[i] for i in reader] != plan["reader_frame_numbers"]
            ):
                raise ValueError("reader frame identities or timestamps disagree with the clock")
            gaps.extend(b - a for a, b in itertools.pairwise(values))
            counts.append(len(reader))
        splits[name] = dict(
            entries=len(counts),
            frames=sum(counts),
            max_frames=max(counts, default=0),
            decisions=sum(n - 1 for n in counts),
        )
    return dict(
        version="shared_reader_clock_contract_v1",
        expected=expected,
        observation_dt=config.observation_dt,
        reader_stride=config.reader_stride,
        nominal_dt=config.observation_dt * config.reader_stride,
        actual_dt=dict(
            min=min(gaps, default=None),
            median=float(np.median(gaps)) if gaps else None,
            max=max(gaps, default=None),
        ),
        max_observations=config.max_observations,
        max_reader_frames=config.max_reader_frames,
        splits=splits,
        truncated=False,
        extent="frozen_selected_frames; no source extent inferred beyond the saved plan",
        source_extent_verified=False,
        action_alignment="observe frame t; execute target frame t+1; first uniform; no final action",
    )
