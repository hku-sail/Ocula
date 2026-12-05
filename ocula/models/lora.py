"""Visual LoRA adapters (PEFT) on the Qwen3-VL vision tower."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from ocula.models.geometry import SensorConfig
from ocula.utils import atomic_save, file_hash

if TYPE_CHECKING:
    from transformers import Qwen3VLForConditionalGeneration

# The linears of every vision block and of the mergers; the patch stem is a Conv3d.
TARGETS = (
    r"(blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])"
    r"|merger\.linear_fc[12]|deepstack_merger_list\.\d+\.linear_fc[12])"
)


def vision_tower(model: Qwen3VLForConditionalGeneration) -> nn.Module:
    return model.model.visual


def add_vision_lora(
    model: Qwen3VLForConditionalGeneration,
    rank: int,
    alpha: int,
    *,
    targets: str = TARGETS,
) -> list[nn.Parameter]:
    """Inject a zero-initialized LoRA (B = 0) into the vision tower; returns its parameters, kept in
    fp32 and the only vision parameters that train."""
    visual = vision_tower(model)
    if any("lora_" in name for name, _ in visual.named_parameters()):
        raise ValueError("the vision tower already has adapters")

    from peft import LoraConfig, inject_adapter_in_model

    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=targets)
    inject_adapter_in_model(config, visual)
    params = []
    for name, param in visual.named_parameters():
        if "lora_" in name:
            param.data = param.data.float()
            param.requires_grad_(True)
            params.append(param)
    if not params:
        raise ValueError("no vision layer matched the LoRA targets")
    return params


def vision_lora_named_parameters(
    model: Qwen3VLForConditionalGeneration,
) -> list[tuple[str, nn.Parameter]]:
    return [(n, p) for n, p in vision_tower(model).named_parameters() if "lora_" in n]


def save_vision_lora(model: Qwen3VLForConditionalGeneration, path: Path | str, meta: dict) -> None:
    """The adapter's state and `meta` (its rank and alpha, and the training contract)."""
    from peft import get_peft_model_state_dict

    state = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(vision_tower(model)).items()}
    atomic_save(dict(state=state, meta=meta), path)


def _restore(model, payload: dict) -> dict:
    from peft import set_peft_model_state_dict

    result = set_peft_model_state_dict(vision_tower(model), payload["state"])
    if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
        raise ValueError(f"adapter mismatch: {result}")
    return payload["meta"]


def load_vision_lora_state(model: Qwen3VLForConditionalGeneration, path: Path | str) -> dict:
    """Restore a saved adapter into the LoRA already injected in `model`; returns its meta."""
    return _restore(model, torch.load(path, map_location="cpu", weights_only=True))


def load_vision_lora(
    model: Qwen3VLForConditionalGeneration,
    path: Path | str,
    merge: bool = True,
    *,
    expected_base_identity: str | None = None,
) -> dict:
    """Load a saved adapter, frozen, and with `merge` fold it into the vision weights, so reads
    compute what the plain model computes (peft's wrappers stay around the merged linears); the
    file's hash becomes the model's adapter identity (the `vision_lora_id` of
    FoveatedEncoder.identity). Returns the adapter's meta."""
    from peft.tuners.lora import LoraLayer

    payload = torch.load(path, map_location="cpu", weights_only=True)
    meta = payload["meta"]
    if expected_base_identity is not None and meta.get("base_identity") != expected_base_identity:
        raise ValueError("vision adapter belongs to another base model")
    add_vision_lora(
        model,
        meta["rank"],
        meta["alpha"],
        targets=((meta.get("contract") or {}).get("vision_lora") or {}).get("targets", TARGETS),
    )
    _restore(model, payload)
    for module in vision_tower(model).modules():
        if isinstance(module, LoraLayer):
            for param in module.parameters():
                param.requires_grad_(False)
            if merge:
                module.merge()
    model._ocula_vision_lora_id = file_hash(path)
    return meta


def adapter_reads(contract: dict, sensor: SensorConfig) -> bool:
    """Whether an adapter trained under `contract` reads `sensor`: the same sensor but for its
    strength, which lies in the trained range."""
    trained = contract.get("sensor") or {}
    low, high = contract.get("alpha_range") or [trained.get("alpha")] * 2
    run = asdict(sensor)
    same = all(run[k] == trained.get(k) for k in run if k != "alpha")
    return same and low is not None and low <= run["alpha"] <= high
