"""Strict manifest, run identity, and per-task journaling shared by both environments."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from . import protocol as wire

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/robotics/eval_robotwin.yaml"
KEY = ("task", "split", "episode_id", "seed", "instruction")
FIELD_ALIASES = {
    "episode_id": "episode",
    "source_hw": "source_resolution",
    "protocol": "observation_protocol",
}
CONTROLS = {
    "topp": "topp_variable_duration_action_boundary_v1",
    "fixed": "fixed15hz_physics250_floor_v1",
}


def load_config(path=DEFAULT_CONFIG):
    config = yaml.safe_load(Path(path).read_text())
    keys = {"control_protocol", "execute_horizon", "window_mode"}
    if not isinstance(config, dict) or config.keys() != keys:
        raise ValueError("expected only control_protocol, execute_horizon and window_mode")
    if config["control_protocol"] not in CONTROLS:
        raise ValueError("unknown control protocol")
    config.update(gaze_update_actions=9, source_hw=[720, 960])
    wire.validate_clock(config)
    return config


def model_identity(root: Path):
    """Fingerprint configuration and weight edges for resume, without streaming the model."""
    for name in (
        "policy_config.json",
        "dataset_statistics.json",
        "config.json",
        "policy.safetensors",
    ):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    digest = hashlib.sha256()
    edge = 1 << 20
    for path in sorted(root.iterdir()):
        if path.suffix not in {".json", ".jinja", ".model", ".safetensors"} and path.name not in {
            "merges.txt",
            "vocab.txt",
        }:
            continue
        if not path.is_file():
            continue
        size = path.stat().st_size
        digest.update(f"{path.name}\0{size}\0".encode())
        with path.open("rb") as stream:
            if path.suffix != ".safetensors" or size <= 2 * edge:
                digest.update(stream.read())
            else:
                digest.update(stream.read(edge))
                stream.seek(-edge, os.SEEK_END)
                digest.update(stream.read(edge))
    return digest.hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected an object at {path}:{number}")
            yield row


def key(row):
    if row.get("replacement_seed") or row.get("instruction_protocol") == "baseline_native_rng":
        raise ValueError("marked non-baseline replacement seed or instruction")
    for field, alias in FIELD_ALIASES.items():
        if row.get(field) is not None and row.get(alias) is not None:
            wire.require_equal(row[field], row[alias], f"{field} and {alias}")
    task = wire.text(row.get("task"), "task")
    if not task.isidentifier() or row.get("split") not in ("clean", "random"):
        raise ValueError("invalid task or split")
    wire.text(row.get("instruction"), "instruction")
    for name in ("episode_id", "seed"):
        if type(row.get(name)) is not int or row[name] < 0:
            raise ValueError(f"invalid {name}")
    return tuple(row[k] for k in KEY)


def manifest(path, config, *, subset=False, tasks=None):
    """Index by slot while retaining the entire five-part key as ground truth."""
    expected = {}
    seeds = set()
    for row in rows(path):
        task, split, episode, seed, _ = key(row)
        slot = task, split, episode
        if slot in expected or (task, split, seed) in seeds:
            raise ValueError(f"duplicate episode or seed at {slot}")
        if tasks is not None and task not in tasks:
            raise ValueError(f"unknown task {task}")
        expected[slot] = {k: row[k] for k in KEY}
        seeds.add((task, split, seed))
    if not expected:
        raise ValueError("empty manifest")
    if not subset:
        roster = tasks if tasks is not None else {t for t, _, _ in expected}
        complete = {(t, s, i) for t in roster for s in ("clean", "random") for i in range(100)}
        if len(complete) != 10000 or expected.keys() != complete:
            raise ValueError("incomplete full evaluation: expected 10000 manifest slots")
    return expected


class ExpertRejectedError(RuntimeError):
    """The expert could not complete the manifest seed."""


POLICY_KEYS = (
    "model_id",
    "protocol",
    "stream_protocol",
    "action_norm_mode",
    "gaze_update_actions",
    "execute_horizon",
    "window_mode",
    "gripper_threshold",
)


def env_contract(config):
    wire_fields = wire.wire_contract()
    result = {k: wire_fields[k] for k in ("image_format", "action_space", "include_state")}
    result.update(
        strict_paired=True,
        control_protocol=CONTROLS[config["control_protocol"]],
        cameras=list(wire.CAMERAS),
        source_hw=config["source_hw"],
    )
    if "robotwin_commit" in config:
        result["robotwin_commit"] = config["robotwin_commit"]
    return result


def policy_contract(config):
    result = dict(
        protocol=wire.PROTOCOL,
        stream_protocol=wire.STREAM_PROTOCOL,
        gripper_threshold=0.49,
        gaze_update_actions=config["gaze_update_actions"],
        execute_horizon=config["execute_horizon"],
        window_mode=config["window_mode"],
    )
    for k in ("model_id", "action_norm_mode"):
        if k in config:
            result[k] = config[k]
    return result


def contract(config):
    return dict(**env_contract(config), **policy_contract(config), action_shape=[50, 14])


def method_fields(row):
    return {k: row.get(k) for k in POLICY_KEYS}


def validate_records(
    records, expected, config, *, model_id=None, norm_mode=None, complete=True, comparison=False
):
    """A comparison shares the environment but permits distinct policy protocols."""
    checked = {}
    protocol = env_contract(config) if comparison else contract(config)
    method = None
    for record in records:
        identity = key(record)
        slot = identity[:3]
        if slot in checked:
            raise ValueError(f"duplicate result at {slot}")
        if slot not in expected or identity != key(expected[slot]):
            raise ValueError(f"unexpected episode, seed or instruction at {slot}")
        rejected = record.get("expert_rejected", False)
        if (
            type(rejected) is not bool
            or "success" not in record
            or (record["success"] is not None if rejected else type(record["success"]) is not bool)
        ):
            raise ValueError(f"invalid rejection or success at {slot}")
        wire.text(record.get("model_id"), "model_id")
        if model_id is not None and model_id != record["model_id"]:
            raise ValueError(f"model identity mismatch at {slot}")
        if not comparison and (
            record.get("action_norm_mode") not in ("q99", "min_max")
            or (norm_mode is not None and record["action_norm_mode"] != norm_mode)
        ):
            raise ValueError(f"normalization mismatch at {slot}")
        fields = method_fields(record)
        if method is None:
            method = fields
            if "robotwin_commit" not in protocol:
                protocol["robotwin_commit"] = record.get("robotwin_commit")
        wire.require_equal(fields, method, f"policy protocol at {slot}")
        wire.require_equal(
            {k: record.get(k) for k in protocol}, protocol, f"environment protocol at {slot}"
        )
        checked[slot] = record
    if complete and expected.keys() != checked.keys():
        raise ValueError(f"missing {len(expected) - len(checked)} episodes")
    return checked


def journal(path, records):
    """Publish a complete JSONL snapshot at each episode boundary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as out:
        try:
            for record in records:
                out.write(wire.encode(record) + "\n")
            out.flush()
            os.chmod(out.name, 0o644)
            os.fsync(out.fileno())
            out.close()
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


def run_cell(expected, path, config, metadata, execute):
    """Retry rejected slots without replacing their seeds."""
    identity = dict(model_id=metadata["model_id"], action_norm_mode=metadata["action_norm_mode"])
    saved = validate_records(
        rows(path) if path.exists() else [],
        expected,
        config,
        model_id=metadata["model_id"],
        norm_mode=metadata["action_norm_mode"],
        complete=False,
    )
    for slot, row in sorted(expected.items()):
        if slot in saved and not saved[slot].get("expert_rejected"):
            continue
        requested = row.copy()
        try:
            success, steps = execute(requested)
        except ExpertRejectedError as error:
            saved[slot] = dict(
                **row,
                **contract(config),
                **identity,
                success=None,
                expert_rejected=True,
                reason=str(error),
                origin="simulation",
            )
            journal(path, saved.values())
            continue
        if key(requested) != key(row):
            raise ValueError(f"seed or instruction changed during execution at {slot}")
        if type(success) is not bool or wire.count(steps) == 0:
            raise ValueError("episode did not return a valid outcome")
        saved[slot] = dict(
            **row,
            **contract(config),
            **identity,
            success=success,
            control_steps=steps,
            origin="simulation",
        )
        journal(path, saved.values())
    return saved
