"""The vision LoRA on a tiny real Qwen3-VL (fp32, CPU): it starts as the base tower, spares the patch
stem, and saves, loads and merges exactly; its gradients through native pairs, including
checkpoint recomputation."""

import copy
from dataclasses import replace

import pytest
import torch

from ocula.data.mcq import answer_token_ids
from ocula.models.geometry import SensorConfig, sensor_layout
from ocula.models.lora import (
    adapter_reads,
    add_vision_lora,
    load_vision_lora,
    save_vision_lora,
    vision_lora_named_parameters,
)
from ocula.models.qwen3 import EmbeddedReader, FoveatedEncoder
from ocula.models.tower import FoveatedTower

PROMPT = "Which colour is the ball?\nA. red\nB. blue\nC. green\nAnswer with only the letter of the correct option."


STAMPS = [0.0, 1.2]


def logits(model, processor):
    """The reader's option logits on two frames encoded through the model's current vision weights."""
    tower = FoveatedTower(model.model.visual)
    encoder = FoveatedEncoder(
        model, tower, SensorConfig(pixels=16384, radius=0.1), weights_id="tiny"
    )
    frames = [
        torch.randint(
            0, 256, (2, 3, 150, 260), dtype=torch.uint8, generator=torch.Generator().manual_seed(k)
        )
        for k in range(2)
    ]
    gaze = torch.tensor([0.4, 0.6])
    layouts = [encoder.layout(f.shape[-2:], gaze, k > 0) for k, f in enumerate(frames)]
    letters = answer_token_ids(processor.tokenizer, tuple("ABC"))
    with torch.no_grad():
        observations = encoder.encode_frames(frames, layouts, [gaze] * 2, taps=False)
        return EmbeddedReader(model, processor).option_logits(observations, STAMPS, PROMPT, letters)


def test_the_vision_lora_starts_as_the_base_tower_spares_the_stem_and_merges(tiny_qwen, tmp_path):
    base, processor = tiny_qwen
    model = copy.deepcopy(base).requires_grad_(False)
    before = logits(model, processor)
    torch.manual_seed(0)
    params = add_vision_lora(model, rank=4, alpha=8)
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert names and all(n.startswith("model.visual.") and "lora_" in n for n in names)
    assert not any("patch_embed" in n for n in names)
    assert any(".merger." in n for n in names) and any("deepstack_merger_list" in n for n in names)
    assert any(".attn.qkv." in n for n in names) and any(".mlp.linear_fc2." in n for n in names)
    assert all(p.dtype == torch.float32 for p in params)
    torch.testing.assert_close(logits(model, processor), before, rtol=0, atol=0)
    with torch.no_grad():
        for p in params:
            p.add_(0.05 * torch.randn_like(p))
    moved = logits(model, processor)
    assert (moved - before).abs().max() > 1e-4
    save_vision_lora(model, tmp_path / "v.pt", dict(rank=4, alpha=8))
    fresh = copy.deepcopy(base).requires_grad_(False)
    assert load_vision_lora(fresh, tmp_path / "v.pt", merge=True) == dict(rank=4, alpha=8)
    torch.testing.assert_close(logits(fresh, processor), moved, rtol=1e-4, atol=1e-4)
    assert not any(p.requires_grad for p in fresh.parameters())


def test_an_adapter_reads_its_sensor_at_any_trained_strength():
    sensor = SensorConfig(pixels=16384, alpha=0.43, radius=0.10)
    contract = dict(sensor=dict(pixels=16384, alpha=0.43, radius=0.10), alpha_range=[0.05, 0.43])
    assert adapter_reads(contract, replace(sensor, alpha=0.26)) and adapter_reads(contract, sensor)
    assert not adapter_reads(contract, replace(sensor, alpha=0.5))
    assert not adapter_reads(contract, replace(sensor, pixels=32768))
    assert not adapter_reads(contract, replace(sensor, radius=0.2, alpha=0.26))
    assert not adapter_reads({}, sensor)


@pytest.mark.parametrize("reader,taps", [(True, (14, 8)), (False, (14, 8)), (True, ())])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_lora_gradients_reach_exactly_the_executed_layers(tiny_qwen, reader, taps, checkpointing):
    model, _ = tiny_qwen
    visual = model.model.visual
    visual.blocks = torch.nn.ModuleList([copy.deepcopy(visual.blocks[i % 3]) for i in range(27)])
    visual.deepstack_visual_indexes = [8, 16, 24]
    visual.config.depth = 27
    model.requires_grad_(False)
    add_vision_lora(model, rank=2, alpha=4)
    tower = FoveatedTower(visual)
    tower.checkpointing = checkpointing
    layout = sensor_layout((80, 120), (0.3, 0.7), True, SensorConfig(pixels=4096, alpha=0.6))
    first = torch.randn(layout.patches, 3, 16, 16)
    second = torch.randn_like(first)
    output = tower(first, tower.geometry([layout]), taps=taps, reader=reader, second=second)
    tensors = list(output.taps.values())
    if reader:
        tensors += [output.embeds, *output.deepstack]
    sum(tensor.square().mean() for tensor in tensors).backward()
    active = {name for name, p in vision_lora_named_parameters(model) if p.grad is not None}
    assert active
    if reader:
        assert len(active) == len(vision_lora_named_parameters(model))
    else:
        assert all("merger" not in name for name in active)
        assert all(int(name.split(".")[1]) <= max(taps) for name in active)
