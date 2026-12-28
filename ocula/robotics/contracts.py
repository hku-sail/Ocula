"""Paired Reader and Predictor exports for repeated single-frame observations."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ocula.models.lora import save_vision_lora
from ocula.models.qwen3 import REPEATED_SINGLE
from ocula.training.predictor import CHECKPOINT_KIND, read_checkpoint
from ocula.utils import atomic_json, atomic_save, file_hash

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
GAZE_STRIDE = 9
WINDOW = 16


def transfer_metadata(transfer: dict) -> dict:
    """Extract the portable part of the training record. Exclude paths and run metadata."""
    hw = transfer["input_resize_hw"]
    if len(hw) != 2 or any(type(n) is not int or n < 1 for n in hw):
        raise ValueError("expected two positive resize dimensions")
    blocks = transfer.get("vision_blocks", list(range(9, 15)))
    if not isinstance(blocks, list) or not all(type(b) is int and b >= 0 for b in blocks):
        raise ValueError("invalid vision blocks")
    record = dict(
        input_resize_hw=list(hw),
        vision_blocks=blocks,
        episode_frames=WINDOW,
        gaze_update_actions=GAZE_STRIDE,
        cameras=list(CAMERAS),
        stem_trainable=False,
    )
    for key, value in record.items():
        if key in transfer and transfer[key] != value:
            raise ValueError(f"incompatible {key}")
    return record


def _check_encoder(encoder: dict) -> None:
    if (
        encoder.get("observation_unit") != REPEATED_SINGLE
        or encoder.get("pair_input") != "copy_first"
    ):
        raise ValueError("expected a single-frame model initialized from a repeated pair")


def export_pair(loop, lora_meta: dict, transfer: dict, out: Path, *, step: int, tag: str) -> dict:
    """Publish a portable pair. Write the manifest only after both payloads exist."""
    if tag not in ("best", "final") or type(step) is not int or step < 0:
        raise ValueError("invalid export tag or step")
    contract = loop.contract()
    encoder = contract["encoder"]
    _check_encoder(encoder)
    transfer = transfer_metadata(transfer)
    out.mkdir(parents=True, exist_ok=True)
    reader, predictor = out / f"vision_lora_{tag}.pt", out / f"predictor_{tag}.pt"
    reader_contract = dict(
        sensor=encoder["sensor"], observation_unit=REPEATED_SINGLE, pair_input="copy_first"
    )
    targets = lora_meta.get("contract", {}).get("vision_lora", {}).get("targets")
    if targets:
        reader_contract["vision_lora"] = {"targets": targets}
    meta = dict(
        rank=lora_meta["rank"],
        alpha=lora_meta["alpha"],
        step=step,
        base_identity=encoder["weights"],
        contract=reader_contract,
        robotics_joint=True,
        robotics_transfer=transfer,
    )
    save_vision_lora(loop.encoder.model, reader, meta)
    encoder["vision_lora_id"] = file_hash(reader)
    atomic_save(
        dict(
            kind=CHECKPOINT_KIND,
            step=step,
            contract=contract,
            state_dict={k: t.float() for k, t in loop.predictor.state_dict().items()},
            robotics_transfer=transfer,
        ),
        predictor,
    )
    path = out / "EXPORTS.json"
    entries = json.loads(path.read_text()) if path.exists() else {}
    entries[tag] = dict(step=step, reader=reader.name, predictor=predictor.name)
    atomic_json(entries, path)
    return entries[tag]


def resolve_export_pair(manifest: Path, tag: str = "best") -> tuple[Path, Path, dict]:
    """Bind the selected adapter to its Predictor and check both before loading."""
    if tag not in ("best", "final"):
        raise ValueError("unknown export tag")
    entry = json.loads(manifest.read_text())[tag]
    paths = []
    for name in ("reader", "predictor"):
        if entry[name] in ("", "..") or Path(entry[name]).name != entry[name]:
            raise ValueError("expected an export filename")
        paths.append(manifest.parent / entry[name])
    reader, predictor = paths
    payload = read_checkpoint(predictor)
    encoder = payload["contract"]["encoder"]
    _check_encoder(encoder)
    if file_hash(reader) != encoder.get("vision_lora_id"):
        raise ValueError("Reader identity mismatch")
    meta = torch.load(reader, map_location="cpu", weights_only=True)["meta"]
    _check_encoder(meta["contract"])
    if not meta.get("robotics_joint") or meta.get("base_identity") != encoder["weights"]:
        raise ValueError("wrong adapted Reader")
    if not (entry["step"] == meta["step"] == payload["step"]):
        raise ValueError("export step mismatch")
    transfer = transfer_metadata(payload["robotics_transfer"])
    if meta.get("robotics_transfer") != transfer or meta["contract"]["sensor"] != encoder["sensor"]:
        raise ValueError("incompatible transfer configuration")
    return reader, predictor, transfer
