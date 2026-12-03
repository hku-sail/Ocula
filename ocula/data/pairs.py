"""Native pairs on a manifest's stride-one reader clock: observation k reads source frames 2k and
2k + 1 at one fixation and is available at frame 2k + 1's time.

The odd-tail conventions differ on purpose. The Reader and the evaluator repeat an odd last
frame as its own pair, so every saved source frame is read and the copy adds no time
(pair_contract, pair_clip_repeat_tail). Predictor windows drop it, so every observation is two real
frames and every decision has a target frame 2k + 2 (pair_clip_drop_tail, pair_window_starts,
validate_pair_timing).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ocula.data.acquisition import Clip, reader_clock


def pair_contract(entry: dict, chunk: int) -> dict:
    """The Reader's native-pair clock of an entry, repeat-tail: an odd last frame is paired with
    itself, as eval pair_clip does."""
    plan = entry["plan"]
    config = plan["config"]
    if config["reader_stride"] != 1:
        raise ValueError("native pair requires the complete stride-one source clock")
    rows = reader_clock(entry)
    if len(rows) < 2:
        raise ValueError("native pair needs two real source frames")
    pairs = [(rows[k], rows[min(k + 1, len(rows) - 1)]) for k in range(0, len(rows), 2)]
    return dict(
        reader_frame_numbers=[a["frame_index"] for a, b in pairs],
        reader_timestamps=[b["pts"] for a, b in pairs],
        pair_source_frame_numbers=[[a["frame_index"], b["frame_index"]] for a, b in pairs],
        pair_source_timestamps=[[a["pts"], b["pts"]] for a, b in pairs],
        padded_tail_frame_numbers=[rows[-1]["frame_index"]] if len(rows) % 2 else [],
        odd_tail_policy="repeat_last_like_eval_pair_clip",
        chunk=chunk,
        observation_unit="native_pair",
        nominal_dt=2 * config["observation_dt"],
        source_reader_stride=1,
        source_observation_dt=config["observation_dt"],
    )


def pair_clip_repeat_tail(clip: Clip) -> Clip:
    """The clip as native pairs, repeat-tail (the Reader and the evaluator): each pair at its
    second frame's time and numbered by its first; an odd last frame pairs with itself, which adds
    no new time."""
    pairs = [(k, min(k + 1, len(clip.frames) - 1)) for k in range(0, len(clip.frames), 2)]
    return Clip(
        [torch.stack([clip.frames[a], clip.frames[b]]) for a, b in pairs],
        [clip.stamps[b] for a, b in pairs],
        [clip.numbers[a] for a, b in pairs],
        clip.records,
    )


def pair_window_starts(entry: dict, labelled: set[int], pairs: int) -> list[int]:
    """Even reader positions where a window of `pairs` pairs can start and still has a labelled
    decision (a target frame 2k + 2 inside the window)."""
    clock = reader_clock(entry)
    span = 2 * pairs
    return [
        first
        for first in range(0, max(len(clock) - span + 1, 1), 2)
        if any(
            clock[j]["frame_index"] in labelled
            for j in range(first + 2, min(first + span, len(clock) - 1), 2)
        )
    ]


def pair_clip_drop_tail(clip: Clip) -> Clip:
    """The clip as native pairs, drop-tail (Predictor windows): frames (2, 3, H, W), each pair's
    time its second frame's and its number its first frame's; an odd last frame is dropped."""
    count = len(clip.frames) // 2
    return Clip(
        [torch.stack([clip.frames[2 * k], clip.frames[2 * k + 1]]) for k in range(count)],
        [clip.stamps[2 * k + 1] for k in range(count)],
        [clip.numbers[2 * k] for k in range(count)],
        clip.records,
    )


def validate_pair_timing(entries: list[dict], labels_path: Path | str, pairs: int) -> dict:
    """Every entry has a pair window with a labelled decision, and every labelled target 2k + 2
    was chosen by the teacher at frame 2k + 1's time (the labels' teacher_meta)."""
    rows = {}
    with Path(labels_path).open() as stream:
        for line in stream:
            row = json.loads(line)
            rows[tuple(row["video"])] = row
    checked = masked = 0
    short = []
    for entry in entries:
        row = rows[tuple(entry["video"])]
        clock = reader_clock(entry)
        if not pair_window_starts(entry, {int(n) for n in row["frames"]}, pairs):
            short.append(entry["video"])
            continue
        for j in range(2, len(clock) - 1, 2):
            number = str(clock[j]["frame_index"])
            if number not in row["frames"]:
                masked += 1
                continue
            meta = row.get("teacher_meta", {}).get(number)
            if (
                meta is None
                or abs(meta["current_time_seconds"] - clock[j - 1]["pts"]) > 1e-6
                or abs(meta["target_time_seconds"] - clock[j]["pts"]) > 1e-6
            ):
                raise ValueError(f"pair teacher clock mismatch: {entry['video']} target {number}")
            checked += 1
    if short:
        raise ValueError(f"entries without a labelled pair window: {short[:8]}")
    if not checked:
        raise ValueError("no labelled pair decision")
    return dict(entries=len(entries), checked_decisions=checked, unlabelled_decisions=masked)
