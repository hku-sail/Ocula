"""Strict validation, resumable per-video ledger, and standard training-split export.

Exports `{labels.jsonl, candidates.jsonl, protocol.json}` directly compatible with
`ocula.data.semantic_gaze.validate_semantic_labels`, `ocula.data.pairs.validate_pair_timing`,
`ocula.training.predictor_loss.load_candidates`, `scripts/data/build_predictor_split.py`,
and `scripts/train_predictor.py`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ocula.data.acquisition import (
    contract_hash,
    reader_clock,
    validate_acquisition_entry,
)
from ocula.data.semantic_gaze import SOURCE, TIMING, VERSION, validate_semantic_labels
from ocula.teacher.client import TeacherClient, TeacherResult, endpoint_identity
from ocula.teacher.packet import (
    DEFAULT_COARSE_PIXELS,
    DEFAULT_HISTORY_FRAMES,
    DEFAULT_MAX_LONG_SIDE,
    build_decision_packet,
    decision_indices,
)
from ocula.utils import atomic_json, atomic_write

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROMPT_PATH = _REPO_ROOT / "configs/teacher/prompt.txt"
DEFAULT_SCHEMA_PATH = _REPO_ROOT / "configs/teacher/schema.json"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return type(value) is int or (isinstance(value, float) and math.isfinite(value))


def validate_against_schema(instance: object, schema: dict[str, Any]) -> None:
    """Pure-Python strict validator for the JSON Schema subset used by
    `configs/teacher/schema.json`."""
    if "anyOf" in schema:
        for branch in schema["anyOf"]:
            try:
                validate_against_schema(instance, branch)
                return
            except ValueError:
                continue
        raise ValueError(f"value {instance!r} matched no anyOf branch")
    kind = schema["type"]
    if kind == "null":
        if instance is not None:
            raise ValueError(f"expected null, got {type(instance).__name__}")
        return
    if kind == "object":
        if not isinstance(instance, dict):
            raise ValueError(f"expected object, got {type(instance).__name__}")
        required = set(schema.get("required", ()))
        props = schema.get("properties", {})
        if not required <= set(instance):
            raise ValueError(f"missing required keys: {sorted(required - set(instance))}")
        if schema.get("additionalProperties") is False and not set(instance) <= set(props):
            raise ValueError(f"unexpected keys: {sorted(set(instance) - set(props))}")
        for key, value in instance.items():
            if key in props:
                validate_against_schema(value, props[key])
        return
    if kind == "array":
        if not isinstance(instance, list):
            raise ValueError(f"expected array, got {type(instance).__name__}")
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise ValueError(f"array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise ValueError(f"array length {len(instance)} > maxItems {schema['maxItems']}")
        for item in instance:
            validate_against_schema(item, schema["items"])
        return
    if kind == "integer":
        if not _is_int(instance):
            raise ValueError(f"expected integer, got {instance!r}")
    elif kind == "number":
        if not _is_finite_number(instance):
            raise ValueError(f"expected finite number, got {instance!r}")
    elif kind == "string":
        if not isinstance(instance, str):
            raise ValueError(f"expected string, got {instance!r}")
    else:
        raise ValueError(f"unsupported schema type: {kind}")

    if "enum" in schema and instance not in schema["enum"]:
        raise ValueError(f"{instance!r} not in {schema['enum']}")
    if "minimum" in schema and instance < schema["minimum"]:
        raise ValueError(f"{instance!r} < minimum {schema['minimum']}")
    if "maximum" in schema and instance > schema["maximum"]:
        raise ValueError(f"{instance!r} > maximum {schema['maximum']}")


def _explicit_unusable_reason(response: dict[str, Any]) -> str | None:
    """Detect caller/model invalid-input envelopes (e.g. obstructed or featureless frame)."""
    if response.get("invalid") is True or response.get("usable") is False:
        reason = response.get("reason") or response.get("invalid_reason") or response.get("error")
        if isinstance(reason, str) and reason.strip():
            return f"teacher_unusable: {reason.strip()}"
        return "teacher_unusable: teacher marked frame unusable"
    status = response.get("status")
    if isinstance(status, str) and status.lower() in ("invalid", "unusable", "masked"):
        reason = response.get("reason") or response.get("error")
        if isinstance(reason, str) and reason.strip():
            return f"teacher_unusable: {reason.strip()}"
        return f"teacher_unusable: status={status}"
    return None


def validate_teacher_response(
    response: object, schema: dict[str, Any], acquisition_mode: str
) -> None:
    """Validate schema, finite `[0, 1]` coordinates, non-increasing importance, and mode rules."""
    if acquisition_mode not in ("single_and_pair", "single_only"):
        raise ValueError(f"unknown acquisition_mode: {acquisition_mode!r}")
    validate_against_schema(response, schema)
    assert isinstance(response, dict)
    candidates = response["candidates"]
    importances = [item["importance"] for item in candidates]
    if importances != sorted(importances, reverse=True):
        raise ValueError("candidates must be sorted by non-increasing importance")
    for item in candidates:
        for field in ("x", "y", "confidence"):
            val = item[field]
            if not _is_finite_number(val) or not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"candidate {field} out of [0, 1] or non-finite: {val!r}")
    pair = response["pair_candidates"]
    if (acquisition_mode == "single_only") != (pair is None):
        raise ValueError(
            f"pair_candidates is incompatible with acquisition_mode={acquisition_mode}"
        )
    if pair is not None:
        indices = [item["index"] for item in pair]
        if len(set(indices)) != len(indices) or any(
            not (0 <= idx < len(candidates)) for idx in indices
        ):
            raise ValueError("pair_candidates indices must be unique and within candidates")
        pair_imp = [item["importance"] for item in pair]
        if pair_imp != sorted(pair_imp, reverse=True):
            raise ValueError("pair_candidates must be sorted by non-increasing importance")


def project_response(
    response: dict[str, Any],
    acquisition_mode: str,
    *,
    mode: str = "pair",
) -> tuple[dict[str, float], list[list[Any]], float]:
    """Project a validated response into `(primary_point, ranked_candidates, confidence)`."""
    if mode not in ("single", "pair") or acquisition_mode not in ("single_only", "single_and_pair"):
        raise ValueError("unknown projection or acquisition mode")
    candidates = response["candidates"]
    if mode == "pair" and acquisition_mode == "single_and_pair":
        pair = response["pair_candidates"]
        assert isinstance(pair, list) and pair
        ranked = []
        for ref in pair:
            base = candidates[ref["index"]]
            ranked.append(
                [
                    float(base["x"]),
                    float(base["y"]),
                    int(ref["importance"]),
                    1 if base["changing"] == "yes" else 0,
                ]
            )
        top = candidates[pair[0]["index"]]
    else:
        ranked = [
            [
                float(item["x"]),
                float(item["y"]),
                int(item["importance"]),
                1 if item["changing"] == "yes" else 0,
            ]
            for item in candidates
        ]
        top = candidates[0]
    point = {"x": float(top["x"]), "y": float(top["y"])}
    return point, ranked, float(top["confidence"])


def _ledger_filename(video: Sequence[str]) -> str:
    digest = hashlib.sha256(
        json.dumps(list(video), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"{digest[:24]}.jsonl"


def _load_ledger_records(out_dir: Path) -> dict[tuple[str, ...], dict[str, Any]]:
    records: dict[tuple[str, ...], dict[str, Any]] = {}
    ledger_dir = out_dir / "ledger"
    if ledger_dir.is_dir():
        for path in sorted(ledger_dir.glob("*.jsonl")):
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            for line in text.splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                records[tuple(row["video"])] = row
    progress_file = out_dir / "progress.jsonl"
    if progress_file.is_file():
        for line in progress_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            records.setdefault(tuple(row["video"]), row)
    return records


def _record_decision(record: dict, result: TeacherResult, schema: dict, mode: str) -> str | None:
    """Keep usable and explicitly quarantined decisions. Return a transport error for retry."""
    packet = result.packet
    frame = str(packet.target_frame_id)
    reason = result.error
    if reason is None and result.response is None:
        reason = "client_error: empty response"
    if reason and reason.startswith("client_error:"):
        return reason

    confidence = None
    if reason is None:
        reason = _explicit_unusable_reason(result.response)
    if reason is None:
        try:
            validate_teacher_response(result.response, schema, packet.acquisition_mode)
        except ValueError as exc:
            reason = f"schema_validation_failed: {exc}"
        else:
            point, ranked, confidence = project_response(
                result.response, packet.acquisition_mode, mode=mode
            )
            record["frames"][frame] = point
            record["candidates"][frame] = ranked
    if reason is not None:
        record["masked_frames"][frame] = reason
    record["teacher_meta"][frame] = {
        "current_time_seconds": packet.current_time_seconds,
        "target_time_seconds": packet.target_time_seconds,
        "confidence": confidence,
    }
    return None


def _label_single_video(
    entry: dict[str, Any],
    indices: list[int],
    expected: list[str],
    client: TeacherClient,
    schema: dict[str, Any],
    *,
    mode: str,
    identity: dict[str, Any],
    existing: dict[str, Any] | None,
    ledger_path: Path,
    history_frames: int,
    max_long_side: int,
    coarse_pixels: int,
    media_root: Path | str | None,
    decode_threads: int,
) -> tuple[dict, bool]:
    if existing and all(existing.get(k) == v for k, v in identity.items()):
        record = existing
    else:
        record = dict(
            identity,
            complete=False,
            resolved_frames=[],
            masked_frames={},
            frames={},
            candidates={},
            teacher_meta={},
        )
    remaining = [
        i for i, frame in zip(indices, expected, strict=True) if frame not in record["teacher_meta"]
    ]
    if not remaining and record["complete"] and record["resolved_frames"] == expected:
        return record, True

    cache = {}
    batch_size = client.config.concurrency
    for first in range(0, len(remaining), batch_size):
        packets = []
        for idx in remaining[first : first + batch_size]:
            pkt = build_decision_packet(
                entry,
                idx,
                mode=mode,
                history_frames=history_frames,
                max_long_side=max_long_side,
                coarse_pixels=coarse_pixels,
                media_root=media_root,
                decoded_cache=cache,
                decode_threads=decode_threads,
            )
            cache = {fid: cache[fid] for fid in pkt.history_frame_ids}
            packets.append(pkt)
        errors = []
        for packet, result in zip(packets, client.label_packets(packets), strict=True):
            if result.packet is not packet:
                raise ValueError("teacher client returned decisions out of order")
            error = _record_decision(record, result, schema, mode)
            if error:
                errors.append(f"frame {packet.target_frame_id}: {error}")
        record["resolved_frames"] = [frame for frame in expected if frame in record["teacher_meta"]]
        record["complete"] = record["resolved_frames"] == expected
        atomic_write(ledger_path, (json.dumps(record, sort_keys=True) + "\n").encode("utf-8"))
        if errors:
            raise RuntimeError(
                f"{entry['video']}: {errors[0]}. Restore the endpoint and use --resume."
            )
    return record, False


def export_teacher_dataset(
    entries: Sequence[dict[str, Any]],
    client: TeacherClient,
    out_dir: Path | str,
    *,
    prompt_path: Path | str = DEFAULT_PROMPT_PATH,
    schema_path: Path | str = DEFAULT_SCHEMA_PATH,
    mode: str = "pair",
    history_frames: int = DEFAULT_HISTORY_FRAMES,
    max_long_side: int = DEFAULT_MAX_LONG_SIDE,
    coarse_pixels: int = DEFAULT_COARSE_PIXELS,
    media_root: Path | str | None = None,
    decode_threads: int = 1,
    resume: bool = False,
    validate_media: bool = False,
    on_video_complete: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run resumable offline teacher labeling and export standard predictor supervision files.

    Writes per-video atomic ledger files under `<out_dir>/ledger/` and exports
    `protocol.json`, `labels.jsonl`, `candidates.jsonl`, and `progress.jsonl`.
    """
    out = Path(out_dir)
    if not resume and any(
        (out / name).exists()
        for name in ("labels.jsonl", "candidates.jsonl", "protocol.json", "ledger")
    ):
        raise FileExistsError(f"{out} already contains teacher outputs; pass --resume to continue")
    if not entries:
        raise ValueError("manifest split has no entries to label")

    prompt_bytes = Path(prompt_path).read_bytes()
    prompt_sha256 = hashlib.sha256(prompt_bytes).hexdigest()
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))

    ledger_dir = out / "ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    cached = _load_ledger_records(out) if resume else {}

    request_contract = {
        "schema_sha256": contract_hash(schema),
        "model": client.config.model,
        "endpoint_sha256": endpoint_identity(client.endpoint),
        "temperature": client.config.temperature,
        "max_tokens": client.config.max_tokens,
        "history_frames": history_frames,
        "max_long_side": max_long_side,
        "coarse_pixels": coarse_pixels,
    }
    if client.schema != schema or client.system_prompt != prompt_bytes.decode("utf-8").replace(
        "\r\n", "\n"
    ):
        raise ValueError("teacher client prompt or schema differs from the export contract")
    if len({tuple(entry["video"]) for entry in entries}) != len(entries):
        raise ValueError("duplicate teacher manifest video")
    planned: list[tuple[dict[str, Any], list[dict[str, Any]], list[int], list[str]]] = []
    for entry in entries:
        if validate_media:
            validate_acquisition_entry(entry, media_root=media_root)
        clock = reader_clock(entry)
        indices = decision_indices(clock, mode=mode, min_history=max(3, history_frames))
        frames_str = [str(clock[i]["frame_index"]) for i in indices]
        if not indices:
            raise ValueError(f"{entry['video']} has no eligible {mode} decision after warmup")
        if mode == "pair" and entry["plan"]["config"]["reader_stride"] != 1:
            raise ValueError("native-pair labeling requires a stride-one reader clock")
        planned.append((entry, clock, indices, frames_str))

    completed: list[dict[str, Any]] = []
    resumed_videos = 0
    labeled_videos = 0
    total = len(planned)
    for pos, (entry, _clock, indices, expected_decisions) in enumerate(planned, 1):
        video_key = tuple(entry["video"])
        identity = dict(
            video=list(video_key),
            parent=entry["parent"],
            entry_sha256=entry["entry_sha256"],
            projection_mode=mode,
            prompt_sha256=prompt_sha256,
            request_sha256=contract_hash(request_contract),
        )
        record, reused = _label_single_video(
            entry,
            indices,
            expected_decisions,
            client,
            schema,
            mode=mode,
            identity=identity,
            existing=cached.get(video_key),
            ledger_path=ledger_dir / _ledger_filename(video_key),
            history_frames=history_frames,
            max_long_side=max_long_side,
            coarse_pixels=coarse_pixels,
            media_root=media_root,
            decode_threads=decode_threads,
        )
        if not record["frames"]:
            raise ValueError(f"{entry['video']} has no usable {mode} decision; inspect its ledger")
        resumed_videos += int(reused)
        labeled_videos += int(not reused)
        completed.append(record)
        if on_video_complete is not None:
            on_video_complete(pos, total, record)

    protocol = {
        "version": VERSION,
        "teacher_source": SOURCE,
        "timing_contract": TIMING,
        "sensor_independent": True,
        "history_policy": "teacher",
        "portfolio_policy": "c1",
        "projection_mode": mode,
        "prompt_sha256": prompt_sha256,
        "teacher_request": request_contract,
        "selected": [
            {
                "video": list(entry["video"]),
                "parent": str(entry["parent"]),
                "entry_sha256": str(entry["entry_sha256"]),
                "reader_frames": [
                    {"frame_index": int(r["frame_index"]), "pts": float(r["pts"])} for r in clock
                ],
                "decision_frames": expected_decisions,
            }
            for entry, clock, _indices, expected_decisions in planned
        ],
    }
    protocol_sha256 = contract_hash(protocol)

    label_lines: list[str] = []
    candidate_lines: list[str] = []
    progress_lines: list[str] = []
    for record in completed:
        label_row = {
            "video": record["video"],
            "parent": record["parent"],
            "source": SOURCE,
            "entry_sha256": record["entry_sha256"],
            "protocol_sha256": protocol_sha256,
            "complete": True,
            "history_policy": "teacher",
            "resolved_frames": record["resolved_frames"],
            "masked_frames": record["masked_frames"],
            "frames": record["frames"],
            "teacher_meta": record["teacher_meta"],
        }
        candidate_row = {
            "video": record["video"],
            "frames": record["candidates"],
        }
        label_lines.append(json.dumps(label_row, sort_keys=True))
        candidate_lines.append(json.dumps(candidate_row, sort_keys=True))
        progress_lines.append(json.dumps(record, sort_keys=True))

    atomic_json(protocol, out / "protocol.json")
    atomic_write(out / "labels.jsonl", ("\n".join(label_lines) + "\n").encode("utf-8"))
    atomic_write(out / "candidates.jsonl", ("\n".join(candidate_lines) + "\n").encode("utf-8"))
    atomic_write(out / "progress.jsonl", ("\n".join(progress_lines) + "\n").encode("utf-8"))

    audit = validate_semantic_labels(out / "labels.jsonl", list(entries), protocol)
    return {
        "videos": len(completed),
        "labeled_videos": labeled_videos,
        "resumed_videos": resumed_videos,
        "labelled_frames": audit["labelled_frames"],
        "masked_frames": audit["masked_frames"],
        "protocol_sha256": protocol_sha256,
        "prompt_sha256": prompt_sha256,
        "out": str(out),
    }
