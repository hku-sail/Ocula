"""The public MCQ evaluator's protocol: the Core8 suite, media access, which source frames a read
sees, native pairs, the seeded random control, manifest and score checks, fixed-denominator
summaries."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import shutil
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ocula.data.acquisition import Clip, resolve_media_path
from ocula.data.pairs import pair_clip_repeat_tail
from ocula.data.source_clock import inspect_video, output_pts
from ocula.data.source_cutoff import (
    cut_legal_indices,
    resolve_frame_cut,
    validate_cutoff_metadata,
)

CORE8 = Path(__file__).resolve().parents[2] / "configs/eval/core8.yaml"


def load_core8(path: Path | str = CORE8) -> dict:
    """The Core8 suite: its manifest directory, datasets in Table 2 order and statistics."""
    return yaml.safe_load(Path(path).read_text())


@contextlib.contextmanager
def local_media(media: str, media_root: Path | str | None = None) -> Iterator[str]:
    """A path to `media`; a `zip:ARCHIVE::MEMBER` is extracted to a temporary file first.

    Relative media or archive paths resolve through `resolve_media_path` (`media_root`,
    `OCULA_MEDIA_ROOT`, CWD if present, or `data/media`).
    """
    if not media.startswith("zip:"):
        yield str(resolve_media_path(media, media_root))
        return
    archive, member = media[4:].split("::")
    archive_path = str(resolve_media_path(archive, media_root))
    folder = tempfile.mkdtemp(prefix="ocula_eval_")
    try:
        with zipfile.ZipFile(archive_path) as handle:
            yield handle.extract(member, folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def parse_frames(frames: str) -> tuple[int, float | None]:
    """(count, clock): `N` is (N, None); `DTs@CAP` is (CAP, DT)."""
    if "@" in frames:
        clock, cap = frames.split("@")
        if (
            not clock.endswith("s")
            or not math.isfinite(float(clock[:-1]))
            or float(clock[:-1]) <= 0
            or int(cap) < 2
        ):
            raise ValueError(f"a clock is DTs@CAP, got {frames!r}")
        return int(cap), float(clock[:-1])
    if int(frames) < 2:
        raise ValueError(f"need at least two frames, got {frames!r}")
    return int(frames), None


def uniform_indices(total: int, frames: int) -> list[int]:
    """`frames` source frame indices spread evenly over `total` frames, first and last
    included; every frame when there are no more than `frames`."""
    if total <= frames:
        return list(range(total))
    return [int(i) for i in np.linspace(0, total - 1, frames).round()]


def clock_indices(stamps: np.ndarray, clock: float) -> list[int]:
    """Latest source observation at each stored tick, with no future tolerance."""
    ticks = np.arange(stamps[0], math.nextafter(float(stamps[-1]), math.inf), clock)
    if not len(ticks):
        # For a singleton zero PTS, the smallest subnormal end / a slow clock
        # can underflow inside arange. The first observation is still legal.
        ticks = np.asarray([stamps[0]])
    chosen = np.searchsorted(stamps, ticks, side="right") - 1
    return list(dict.fromkeys(int(index) for index in chosen))


def sample_frames(pts: list[float], legal: list[int], frames: str) -> list[int]:
    """The source frame indices a read sees (shared by every read and by the gaze export)."""
    count, clock = parse_frames(frames)
    if not legal:
        raise ValueError("no decodable frames in the permitted temporal window")
    if clock is None:
        return [legal[k] for k in uniform_indices(len(legal), count)]
    stamps = np.asarray([pts[i] for i in legal])
    picked = [legal[k] for k in clock_indices(stamps, clock)]
    return [picked[k] for k in uniform_indices(len(picked), count)]


def sampling_receipt(
    pts: list[float], legal: list[int], indices: list[int], frames_spec: str
) -> dict:
    """Record the realized clock, including retrospective cap thinning."""
    count, clock = parse_frames(frames_spec)
    stamps = np.asarray([pts[i] for i in indices])
    gaps = np.diff(stamps)
    candidates = len(legal)
    if clock is not None:
        source = np.asarray([pts[i] for i in legal])
        candidates = len(clock_indices(source, clock))
    return dict(
        spec=frames_spec,
        requested_clock_seconds=clock,
        frame_cap=count,
        temporal_protocol_revision="half_open_strict_clock_v2",
        clock_comparison="stored_source_pts <= stored_tick; no future tolerance",
        candidates_before_cap=candidates,
        cap_applied=candidates > count,
        causal_unknown_horizon_clock=False,
        scope="retrospective finite-window sampling; cap thinning uses the window endpoint",
        selected_indices=list(indices),
        selected_pts=stamps.tolist(),
        interval_seconds_min_median_max=(
            [float(gaps.min()), float(np.median(gaps)), float(gaps.max())] if len(gaps) else None
        ),
    )


def decodable(pts: list[float]) -> list[int]:
    """Indices of frames a decoder outputs (pre-roll packets with negative PTS never are)."""
    return [index for index, stamp in enumerate(pts) if stamp >= 0]


def legal_frames(media: str, video: dict) -> tuple[list[float], list[int], dict | None]:
    """(source PTS, the decodable indices inside the video's frame cut, the resolved cut or None)
    of the local file `media`: the frames a read of `video` may sample."""
    pts = inspect_video(media)["pts"]
    legal = decodable(pts)
    cut = resolve_frame_cut(media, video["frame_cut"]) if "frame_cut" in video else None
    if cut is not None:
        legal = cut_legal_indices(pts, legal, cut)
    return pts, legal, cut


def decoded_frames(media: str, pts: list[float], legal: list[int], cut: dict | None) -> list[int]:
    """`legal` without the frames the decoder never outputs (an edit-list tail); a required cut
    stops the decode at its boundary."""
    limit = cut["stop_exclusive"] if cut is not None and cut.get("required") else None
    output = output_pts(media, frame_limit=limit)
    return [index for index in legal if pts[index] in output]


def shrink_short_side(frame: np.ndarray, side: int | None) -> np.ndarray:
    """(H, W, 3) uint8 with its short side at most `side` (bicubic, antialiased, on the CPU)."""
    height, width = frame.shape[:2]
    if side is None or min(height, width) <= side:
        return frame
    scale = side / min(height, width)
    size = (max(1, round(height * scale)), max(1, round(width * scale)))
    video = torch.from_numpy(frame[None].copy()).permute(0, 3, 1, 2).float()
    video = F.interpolate(video, size=size, mode="bicubic", antialias=True, align_corners=False)
    return video.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()[0]


def pair_clip(
    frames: list[torch.Tensor], pts: list[float], indices: list[int], records: list[dict]
) -> Clip:
    """The sampled frames (source indices `indices`) as native pairs: pair_clip_repeat_tail."""
    return pair_clip_repeat_tail(Clip(frames, [pts[i] for i in indices], list(indices), records))


def seeded_random_gaze(
    seed: int | None, video: tuple, episode_frame: int, frame: int
) -> tuple[float, float]:
    """A point uniform in the unit square, keyed by (seed, video, the episode's first source frame,
    source frame): the same across ranks, retries and question order."""
    identity = json.dumps([seed, list(video), episode_frame, frame], separators=(",", ":"))
    key = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:16], "big")
    return tuple(float(value) for value in np.random.default_rng(key).uniform(size=2))


def video_parent(video: dict) -> str:
    """Source-video identity shared by score rows and exported gaze labels."""
    parent = video.get("parent")
    if parent is None or (isinstance(parent, str) and not parent.strip()):
        return f"{video['bench']}:{video['video_id']}"
    return parent


def validate_unit(video: dict) -> None:
    """The frame rules of one evaluation unit: its cut contract. A read samples the whole video, so
    a question `window` (HD-EPIC) is refused rather than ignored."""
    validate_cutoff_metadata(video)
    if "window" in video:
        raise ValueError(f"question windows are not supported: {video.get('video_id')!r}")


def validate_manifest(videos: list[dict]) -> None:
    """Reject ambiguous IDs and invalid MCQ inputs before model loading."""
    if not videos:
        raise ValueError("empty evaluation manifest")
    units, questions = set(), set()
    for video in videos:
        key = (video["bench"], video["video_id"])
        if key in units:
            raise ValueError(f"duplicate evaluation unit: {key}")
        units.add(key)
        validate_unit(video)
        if not video.get("media") or not video.get("records"):
            raise ValueError(f"missing media or questions: {key}")
        for record in video["records"]:
            uid = record["question_uid"]
            if not isinstance(uid, str) or not uid or uid in questions:
                raise ValueError(f"empty or duplicate question UID: {uid!r}")
            questions.add(uid)
            options = record.get("options", [])
            if (
                record.get("task_type", "mcq") != "mcq"
                or not record.get("question", "").strip()
                or not 2 <= len(options) <= 26
                or any(not str(o).strip() for o in options)
                or record.get("answer") not in [chr(65 + k) for k in range(len(options))]
            ):
                raise ValueError(f"invalid MCQ record: {uid}")


def validate_scores(rows: list[dict], records: list[dict]) -> None:
    """Raise unless the score rows cover exactly the manifest questions, each with a valid score."""
    expected = {r["question_uid"] for r in records}
    if len(rows) != len(expected) or {r["uid"] for r in rows} != expected:
        raise ValueError("incomplete or duplicate question scores")
    for row in rows:
        if (
            row["correct"] not in (0.0, 1.0)
            or not math.isfinite(row["logp"])
            or not isinstance(row["visual_tokens"], int)
            or row["visual_tokens"] <= 0
        ):
            raise ValueError(f"invalid score: {row['uid']}")


def fixed_denominator_summary(rows: list[dict], videos: list[dict]) -> dict:
    """Accuracy over every manifest question (a failed or unanswered one scores zero) and the mean
    visual tokens of the answered ones; a missing logp or token count is never fabricated."""
    roster = {r["question_uid"]: r for v in videos for r in v["records"]}
    observed = {r["uid"]: r for r in rows}
    if len(observed) != len(rows) or not set(observed) <= set(roster):
        raise ValueError("duplicate or unexpected output question UID")

    def acc(uids):
        answered = [observed[u] for u in uids if u in observed]
        return dict(
            n=len(uids),
            answered=len(answered),
            acc=100 * sum(r["correct"] for r in answered) / len(uids),
        )

    missing = sorted(set(roster) - set(observed))
    out = dict(
        overall=acc(list(roster)),
        coverage=dict(
            expected_questions=len(roster),
            answered_questions=len(rows),
            fraction=len(rows) / len(roster),
            missing_question_uids=missing,
        ),
        complete=not missing,
        tokens=sum(r["visual_tokens"] for r in rows) / len(rows) if rows else None,
    )
    if rows:
        out["answered_only_acc"] = 100 * sum(r["correct"] for r in rows) / len(rows)
        elapsed = {(r["bench"], r["video"]): r["seconds"] for r in rows}
        out["seconds_per_video"] = sum(elapsed.values()) / len(elapsed)
    for key in ("duration", "category"):
        groups = {}
        for uid, record in roster.items():
            value = record.get("meta", {}).get(key)
            if value is not None:
                groups.setdefault(value, []).append(uid)
        if groups:
            out[key] = {value: acc(uids) for value, uids in groups.items()}
    return out
