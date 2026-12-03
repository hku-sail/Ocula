"""Structure-independent, causal next-frame point supervision: the semantic label protocol's
identifiers and the validation of an imported label file against its frozen protocol.

Confidence is audit metadata, never a gate, a spread, or a loss weight. A
resolved invalid/quarantined decision has no entry in ``frames`` and no loss.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from ocula.data.acquisition import (
    contract_hash,
)

VERSION = "semantic_gaze_v1"
SOURCE = "causal_semantic_gaze_v1"
TIMING = "semantic_gaze_next_execution_pts_v1"


def read_jsonl(path: Path | str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def validate_response(response: dict) -> None:
    if not isinstance(response, dict) or set(response) != {"gaze_point", "confidence"}:
        raise ValueError("semantic response needs exactly gaze_point and confidence")
    point = response["gaze_point"]
    if not isinstance(point, dict) or set(point) != {"x", "y"}:
        raise ValueError("semantic gaze point needs exactly x and y")
    for value in (*point.values(), response["confidence"]):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("semantic coordinates/confidence must be finite numbers in [0,1]")


def reader_frames(entry: dict) -> list[dict]:
    plan = entry["plan"]
    return [plan["selected"][i] for i in plan["reader_indices"]]


def validate_semantic_labels(path: Path | str, entries: list[dict], protocol: dict) -> dict:
    """Validate sparse point labels against a frozen, sensor-free protocol."""
    if protocol.get("teacher_source") != SOURCE or protocol.get("sensor_independent") is not True:
        raise ValueError("expected an explicit sensor-independent semantic protocol")
    if protocol.get("timing_contract") != TIMING or protocol.get("version") != VERSION:
        raise ValueError("unknown semantic timing/protocol")
    if protocol.get("student_history"):
        raise ValueError("labels from a student's history (DAgger) are not supported")
    protocol_sha256 = contract_hash(protocol)
    selected = {tuple(row["video"]): row for row in protocol["selected"]}
    if len(selected) != len(protocol["selected"]):
        raise ValueError("duplicate semantic protocol video")
    by_video = {tuple(e["video"]): e for e in entries}
    seen = set()
    counts = Counter()
    for row in read_jsonl(path):
        key = tuple(row["video"])
        if key in seen or key not in by_video or key not in selected:
            raise ValueError("semantic label video outside entries/protocol or duplicated")
        seen.add(key)
        entry, chosen = by_video[key], selected[key]
        clock = reader_frames(entry)
        expected_clock = [dict(frame_index=r["frame_index"], pts=r["pts"]) for r in clock]
        if (
            row.get("source") != SOURCE
            or row.get("parent") != entry["parent"]
            or row.get("entry_sha256") != entry["entry_sha256"]
            or row.get("protocol_sha256") != protocol_sha256
            or row.get("complete") is not True
            or chosen["reader_frames"] != expected_clock
            or chosen["entry_sha256"] != entry["entry_sha256"]
            or chosen["parent"] != entry["parent"]
        ):
            raise ValueError("semantic label identity/clock differs from its frozen protocol")
        decision_frames = set(chosen["decision_frames"])
        if not decision_frames <= {str(r["frame_index"]) for r in clock[3:]}:
            raise ValueError("semantic decision lacks causal warmup or is outside the reader clock")
        resolved, masked = row.get("resolved_frames"), row.get("masked_frames")
        if not isinstance(resolved, list) or len(resolved) != len(set(resolved)):
            raise ValueError("semantic resolved frames must be unique")
        if not isinstance(masked, dict) or set(resolved) != decision_frames:
            raise ValueError("semantic collection has unresolved decisions")
        if not set(masked) <= decision_frames or set(row["frames"]) != decision_frames - set(
            masked
        ):
            raise ValueError("semantic masks and point labels must partition resolved decisions")
        if not all(isinstance(reason, str) and reason for reason in masked.values()):
            raise ValueError("semantic masks need an explicit reason")
        if row.get("history_policy") != "teacher" or "execution_frames" in row or "targets" in row:
            raise ValueError("semantic point supervision must not invent gates/mixtures/history")
        if set(row.get("teacher_meta", {})) != decision_frames:
            raise ValueError("semantic provenance must cover all resolved decisions")
        by_frame = {str(r["frame_index"]): i for i, r in enumerate(clock)}
        for number, meta in row["teacher_meta"].items():
            index = by_frame[number]
            if (
                meta.get("target_time_seconds") != clock[index]["pts"]
                or meta.get("current_time_seconds") != clock[index - 1]["pts"]
            ):
                raise ValueError("semantic point provenance has a stale or nominal target")
        for frame, point in row["frames"].items():
            validate_response(
                dict(gaze_point=point, confidence=row["teacher_meta"][frame]["confidence"])
            )
        counts.update(videos=1, labelled_frames=len(row["frames"]), masked_frames=len(masked))
    if seen != set(by_video):
        raise ValueError("semantic labels must cover the requested entries exactly")
    return dict(counts, gate_labels=0, confidence_used_as_weight=False, sensor_independent=True)
