"""Offline gaze teacher protocol assets (configs/teacher) are structurally valid, self-consistent,
and free of internal version or project identifiers."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import pytest

TEACHER_DIR = Path(__file__).resolve().parents[1] / "configs/teacher"
VERSIONED_PROTOCOL_RE = re.compile(r"(?:semantic|ranked|ocula)_[a-z_]*_v\d+", re.IGNORECASE)
EXPECTED_FILES = {
    "README.md",
    "prompt.txt",
    "schema.json",
    "request.example.json",
    "response.example.json",
}


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_against_schema(instance: object, schema: dict) -> None:
    """Strict validator for the subset of JSON Schema used by configs/teacher/schema.json."""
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
            raise ValueError("expected object")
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
            raise ValueError("expected array")
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise ValueError("too few items")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise ValueError("too many items")
        for item in instance:
            validate_against_schema(item, schema["items"])
        return
    if kind == "integer":
        if not _is_int(instance):
            raise ValueError(f"expected integer, got {instance!r}")
    elif kind == "number":
        if not _is_number(instance):
            raise ValueError(f"expected finite number, got {instance!r}")
    elif kind == "string":
        if not isinstance(instance, str):
            raise ValueError(f"expected string, got {instance!r}")
    else:
        raise ValueError(f"unsupported schema type: {kind}")
    if "enum" in schema and instance not in schema["enum"]:
        raise ValueError(f"{instance!r} not in {schema['enum']}")
    if "minimum" in schema and instance < schema["minimum"]:
        raise ValueError(f"{instance!r} < {schema['minimum']}")
    if "maximum" in schema and instance > schema["maximum"]:
        raise ValueError(f"{instance!r} > {schema['maximum']}")


def validate_teacher_semantics(response: dict, schema: dict, mode: str) -> None:
    """Schema validation plus prompt invariants (non-increasing importance, unique valid indices)."""
    validate_against_schema(response, schema)
    candidates = response["candidates"]
    importances = [item["importance"] for item in candidates]
    if importances != sorted(importances, reverse=True):
        raise ValueError("candidates must be sorted by non-increasing importance")
    pair = response["pair_candidates"]
    if (mode == "single_only") != (pair is None):
        raise ValueError(f"pair_candidates is incompatible with {mode}")
    if pair is not None:
        indices = [item["index"] for item in pair]
        if len(set(indices)) != len(indices) or any(i >= len(candidates) for i in indices):
            raise ValueError("pair_candidates indices must be unique and within candidates")
        pair_imp = [item["importance"] for item in pair]
        if pair_imp != sorted(pair_imp, reverse=True):
            raise ValueError("pair_candidates must be sorted by non-increasing importance")


def test_teacher_protocol_files_exist_and_have_no_legacy_identifiers():
    present = {path.name for path in TEACHER_DIR.iterdir() if path.is_file()}
    assert present == EXPECTED_FILES
    for name in sorted(EXPECTED_FILES):
        text = (TEACHER_DIR / name).read_text(encoding="utf-8")
        assert text.strip(), f"{name} is empty"
        assert VERSIONED_PROTOCOL_RE.search(text) is None, f"{name} contains versioned protocol tag"


def test_teacher_request_and_response_examples_satisfy_protocol():
    schema = json.loads((TEACHER_DIR / "schema.json").read_text(encoding="utf-8"))
    request = json.loads((TEACHER_DIR / "request.example.json").read_text(encoding="utf-8"))
    response = json.loads((TEACHER_DIR / "response.example.json").read_text(encoding="utf-8"))

    assert schema["type"] == "object" and schema["additionalProperties"] is False
    assert set(schema["required"]) == {"candidates", "pair_candidates"}
    assert request["protocol"] == "ocula_ranked_gaze"
    times = [frame["time_seconds"] for frame in request["frames"]]
    assert times == sorted(times) and times[-1] == request["current_time_seconds"]
    assert request["current_time_seconds"] < request["target_time_seconds"]
    planned = request["planned_acquisition"]
    assert planned["mode"] == "single_and_pair" and len(planned["frames"]) == 2
    assert planned["frames"][0]["time_seconds"] == request["target_time_seconds"]
    coarse = request["coarse_reference"]
    assert coarse["frame_id"] == request["frames"][-1]["frame_id"]
    assert coarse["nominal_pixel_budget"] == 16384

    validate_teacher_semantics(response, schema, planned["mode"])
    # single_only case with null pair_candidates is also valid.
    single_only = dict(response, pair_candidates=None)
    validate_teacher_semantics(single_only, schema, "single_only")
    with pytest.raises(ValueError, match="single_and_pair"):
        validate_teacher_semantics(single_only, schema, "single_and_pair")
    with pytest.raises(ValueError, match="single_only"):
        validate_teacher_semantics(response, schema, "single_only")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(extra=1),
        lambda r: r.update(candidates=[]),
        lambda r: r["candidates"][0].update(x=1.2),
        lambda r: r["candidates"][0].update(importance=True),
        lambda r: r["candidates"][0].update(changing="maybe"),
        lambda r: r["candidates"].reverse(),
        lambda r: r.update(pair_candidates=[{"index": 2, "importance": 3}]),
        lambda r: r.update(
            pair_candidates=[{"index": 0, "importance": 3}, {"index": 0, "importance": 2}]
        ),
    ],
    ids=[
        "extra_field",
        "empty_candidates",
        "oob_coord",
        "bool_importance",
        "bad_changing",
        "unsorted_importance",
        "oob_pair_index",
        "duplicate_pair_index",
    ],
)
def test_teacher_schema_rejects_invalid_responses(mutate):
    schema = json.loads((TEACHER_DIR / "schema.json").read_text(encoding="utf-8"))
    response = copy.deepcopy(
        json.loads((TEACHER_DIR / "response.example.json").read_text(encoding="utf-8"))
    )
    mutate(response)
    with pytest.raises(ValueError):
        validate_teacher_semantics(response, schema, "single_and_pair")
