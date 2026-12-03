"""YAML and JSON configuration for the training entry points.

A command declares its configuration as (nested) dataclasses.  `load_config`
reads a YAML or JSON mapping, applies `key.path=value` overrides from the command
line, and builds the dataclass.  Unknown keys are an error at this boundary,
so a misspelt option cannot silently fall back to a default.
"""

from __future__ import annotations

import dataclasses
import json
import types
import typing
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


def load_yaml(path: Path | str) -> dict[str, Any]:
    """The top-level mapping of a YAML or JSON file."""
    source = Path(path)
    text = source.read_text()
    # JSON scientific notation such as 3e-05 is a number, but PyYAML's
    # YAML 1.1 resolver treats it as a string without a decimal point.
    payload = json.loads(text) if source.suffix.lower() == ".json" else (yaml.safe_load(text) or {})
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: the top level must be a mapping")
    return payload


def apply_overrides(
    mapping: dict[str, Any], overrides: list[str] | tuple[str, ...]
) -> dict[str, Any]:
    """`a.b=value` sets mapping["a"]["b"]; the value is parsed as YAML."""
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        cursor = mapping
        parts = key.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
            if not isinstance(cursor, dict):
                raise ValueError(f"override {item!r} descends into a non-mapping at {part!r}")
        cursor[parts[-1]] = yaml.safe_load(raw)
    return mapping


def _resolve(annotation: Any) -> Any:
    """The concrete type behind an annotation, unwrapping `X | None`."""
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        inner = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _resolve(inner[0]) if len(inner) == 1 else annotation
    return origin or annotation


def build(cls: type[T], mapping: dict[str, Any], *, path: str = "") -> T:
    """Instantiate a dataclass from a mapping, recursing into dataclass fields."""
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    hints = typing.get_type_hints(cls)
    known = {field.name for field in dataclasses.fields(cls)}
    unknown = sorted(set(mapping) - known)
    if unknown:
        raise ValueError(f"unknown config keys {unknown} under {path or 'top level'}")
    values: dict[str, Any] = {}
    for name, value in mapping.items():
        target = _resolve(hints[name])
        where = f"{path}.{name}" if path else name
        if value is None:
            values[name] = None
        elif isinstance(target, type) and dataclasses.is_dataclass(target):
            if not isinstance(value, dict):
                raise ValueError(f"{where} must be a mapping")
            values[name] = build(target, value, path=where)
        elif target is tuple and isinstance(value, list):
            values[name] = tuple(value)
        else:
            values[name] = value
    return cls(**values)


def load_config(cls: type[T], path: Path | str, overrides: list[str] | tuple[str, ...] = ()) -> T:
    """The dataclass `cls` built from the file at `path` with `key.path=value` overrides."""
    return build(cls, apply_overrides(load_yaml(path), overrides))
