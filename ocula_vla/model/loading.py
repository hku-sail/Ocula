"""Construct a policy from one complete local directory or a Hub snapshot."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ocula.models.geometry import SensorConfig
from ocula.models.lora import add_vision_lora
from ocula.models.predictor import GazePredictor, GazePredictorConfig
from ocula.models.qwen3 import FoveatedEncoder
from ocula.models.tower import FoveatedTower
from ocula.robotics.contracts import transfer_metadata
from ocula.rollout import AcquisitionLoop
from ocula_vla.model.interface import OculaVLA, OculaVLAInterface
from ocula_vla.normalization import ActionNormalizer

EMBEDDING = "qwen_vl_interface.model.model.language_model.embed_tokens.weight"
LM_HEAD = "qwen_vl_interface.model.lm_head.weight"


def _restore_buffers(backbone, tower):
    """Meta construction skips nonpersistent rotary tables and the derived stem cache."""
    vision = backbone.model.visual
    language = backbone.model.language_model
    dim = vision.config.hidden_size // vision.config.num_heads
    vision.add_module("rotary_pos_emb", type(vision.rotary_pos_emb)(dim // 2))
    language.add_module("rotary_emb", type(language.rotary_emb)(config=backbone.config.text_config))
    weight = vision.patch_embed.proj.weight.detach().float()
    slices = weight.permute(2, 0, 1, 3, 4).flatten(2)
    tower.register_buffer("stem_slices", slices, persistent=False)


def load_policy(source: str | Path, *, revision: str | None, device: str, local_files_only: bool):
    """The policy snapshot owns all learned tensors, including the adapted vision tower."""
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

    root = Path(source).expanduser()
    if not root.is_dir():
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                str(source),
                revision=revision,
                local_files_only=local_files_only,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
            )
        )
    data = json.loads((root / "policy_config.json").read_text())
    if data["format"] != "ocula_vla_v1":
        raise ValueError("unsupported policy format")
    spec = data["framework"]["ocula"]
    transfer = transfer_metadata(spec["robotics_transfer"])
    contract = spec["contract"]
    enc = contract["encoder"]
    stats = json.loads((root / "dataset_statistics.json").read_text())
    normalizer = ActionNormalizer.from_statistics(stats, spec["action_norm_mode"])
    config = Qwen3VLConfig.from_pretrained(root, local_files_only=True)
    taps = tuple(enc["tap_blocks"])
    vision = config.vision_config
    if (
        not taps
        or any(type(i) is not int or not 0 <= i < vision.depth for i in taps)
        or contract["predictor"]["feature_dim"] != vision.hidden_size * len(taps)
    ):
        raise ValueError("invalid visual tap_blocks or predictor feature dimension")
    # Preserve the base Qwen tokenizer's segmentation across local snapshot reloads.
    processor = AutoProcessor.from_pretrained(root, local_files_only=True, fix_mistral_regex=False)
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[spec["dtype"]]
    for part in (config, config.text_config, config.vision_config):
        part.update({"dtype": dtype})
    tied = config.tie_word_embeddings or config.text_config.tie_word_embeddings
    config.text_config.update({"tie_word_embeddings": tied})
    with torch.device("meta"):
        backbone = Qwen3VLForConditionalGeneration(config)
        backbone.set_attn_implementation("sdpa")
        if spec.get("vision_lora"):
            add_vision_lora(backbone, **spec["vision_lora"])
        tower = FoveatedTower(
            backbone.model.visual, live_stem=True, gaze_blocks=transfer["vision_blocks"]
        )
    encoder = FoveatedEncoder(
        backbone,
        tower,
        SensorConfig(**enc["sensor"]),
        weights_id=enc["weights"],
        tap_blocks=taps,
        observation_unit=enc["observation_unit"],
        pair_input=enc.get("pair_input", "native"),
    )
    decoder = contract.get("training_decoder", {})
    loop = AcquisitionLoop(
        GazePredictor(GazePredictorConfig(**contract["predictor"])),
        encoder,
        nominal_dt=contract["nominal_dt"],
        prior=tuple(contract["prior"]),
        initial_read="centre_warp",
        decode_mode=decoder.get("mode", "greedy"),
        ior_dwell=decoder.get("dwell", 3),
        ior_radius=decoder.get("radius", 0.1),
    )
    expected = loop.contract()
    expected["encoder"]["dtype"] = "torch." + spec["dtype"]
    if expected != contract:
        raise ValueError("policy observation or reset contract mismatch")
    interface = OculaVLAInterface(loop, processor, tuple(transfer["input_resize_hw"]))
    with torch.device("meta"):
        model = OculaVLA(interface)
    state = load_file(root / "policy.safetensors", device="cpu")
    if tied and EMBEDDING in state:
        if LM_HEAD in state and not torch.equal(state[LM_HEAD], state[EMBEDDING]):
            raise ValueError("conflicting tied embeddings")
        state[LM_HEAD] = state[EMBEDDING]
    model.load_state_dict(state, strict=True, assign=True)
    del state
    _restore_buffers(backbone, tower)
    backbone.tie_weights()
    model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    loop.predictor.float()
    return model, normalizer, spec["source_hw"]
