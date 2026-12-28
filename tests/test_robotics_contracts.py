"""CPU reference checks for repeated observations and paired exports."""

import json
from copy import deepcopy

import pytest
import torch
from torch import nn

from ocula.models.layers import PredictorAttention
from ocula.models.lora import add_vision_lora, load_vision_lora
from ocula.models.qwen3 import REPEATED_SINGLE
from ocula.models.tower import FoveatedTower
from ocula.robotics.contracts import export_pair, resolve_export_pair
from ocula.training.predictor import loop_from_checkpoint
from tests.fakes import pairs


@pytest.mark.parametrize("indices", [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)])
def test_attention_aliases(indices):
    torch.manual_seed(47)
    model = PredictorAttention(16, 2)
    source = [torch.randn(2, 8, 16, requires_grad=True) for _ in range(3)]
    inputs = [x[:, ::2] for x in source]
    qkv = [inputs[i] for i in indices]
    ref = [x.transpose(0, 1).contiguous() for x in inputs]
    assert all(t.is_contiguous() for t in ref)
    y = nn.MultiheadAttention.forward(model, *(ref[i] for i in indices), need_weights=False)[
        0
    ].transpose(0, 1)
    params = [*model.parameters(), *(source[i] for i in sorted(set(indices)))]
    gradients = torch.autograd.grad(y.square().sum(), params)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    for fn in (model, compiled):
        out = fn(*qkv, need_weights=False)[0]
        assert torch.equal(out, y)
        for actual, expected in zip(
            torch.autograd.grad(out.square().sum(), params), gradients, strict=True
        ):
            assert torch.equal(actual, expected)


def repeated(loop):
    loop.encoder.pair_input = "copy_first"
    loop.encoder.observation_unit = REPEATED_SINGLE
    return loop.encoder


def prepare(encoder):
    frames = pairs(3, 96, 96)
    points = [torch.tensor([0.4, 0.3]), torch.tensor([0.3, 0.5]), torch.tensor([0.6, 0.6])]
    layouts = [encoder.layout((96, 96), p, True) for p in points]
    prepared = encoder.prepare_frames([x[0] for x in frames], layouts, points)
    assert prepared.patches is prepared.second
    assert torch.equal(prepared.patches, encoder.prepare_frames(frames, layouts, points).patches)
    return prepared


@pytest.mark.parametrize("checkpointing", [False, True])
def test_live_stem_and_selective_gradients(tiny_predictor, checkpointing):
    encoder = repeated(tiny_predictor)
    visual = encoder.model.model.visual
    add_vision_lora(encoder.model, 2, 4)
    visual.requires_grad_(True)
    assert not encoder.tower.live_stem
    encoder.tower = FoveatedTower(visual, live_stem=True, gaze_blocks=(1,))
    encoder.tower.checkpointing = checkpointing
    prepared = prepare(encoder)
    gaze = encoder.encode_prepared(prepared, gradient_scope="gaze", reader_outputs=False)
    gaze[0].deep.square().sum().backward()
    touched = [k for k, p in visual.named_parameters() if p.grad is not None]
    assert touched and all("blocks.1." in k and "lora_" in k for k in touched)
    visual.zero_grad(set_to_none=True)
    read = encoder.encode_prepared(prepared, gradient_scope="full")
    read[0].embeds.square().sum().backward()
    assert all(g.abs().sum() > 0 for g in visual.patch_embed.proj.weight.grad.unbind(2))
    assert encoder.tower.stem.weight.grad is None


def test_portable_pair(tiny_predictor, tmp_path):
    assert "pair_input" not in tiny_predictor.contract()["encoder"]
    encoder = repeated(tiny_predictor)
    model = deepcopy(encoder.model)
    add_vision_lora(encoder.model, 2, 4)
    manifest = tmp_path / "EXPORTS.json"
    transfer = dict(input_resize_hw=[960, 960], workspace="private")
    tiny_predictor.predictor.bfloat16()
    for step, tag in enumerate(("best", "final")):
        export_pair(tiny_predictor, dict(rank=2, alpha=4), transfer, tmp_path, step=step, tag=tag)
    reader, predictor, metadata = resolve_export_pair(manifest)
    assert "workspace" not in metadata and metadata["input_resize_hw"] == [960, 960]
    load_vision_lora(model, reader, merge=False)
    with pytest.raises(ValueError, match="native frame pairs"):
        loop_from_checkpoint(predictor, model, FoveatedTower(model.model.visual), device="cpu")
    loaded, payload = loop_from_checkpoint(
        predictor,
        model,
        FoveatedTower(model.model.visual),
        device="cpu",
        allow_repeated_single=True,
    )
    assert all(t.dtype == torch.float32 for t in payload["state_dict"].values())
    assert payload["step"] == 0 and loaded.contract() == payload["contract"]
    assert loaded.encoder.observation_unit == REPEATED_SINGLE
    assert resolve_export_pair(manifest, "final")[0] != reader
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for path in (manifest, reader, predictor):
        (snapshot / path.name).symlink_to(path)
    linked_reader, linked_predictor, linked_meta = resolve_export_pair(snapshot / manifest.name)
    assert linked_reader.samefile(reader) and linked_predictor.samefile(predictor)
    assert linked_meta == metadata
    entries = json.loads(manifest.read_text())
    for invalid in ("", "..", "../outside", "/absolute"):
        bad = dict(entries["best"], reader=invalid)
        manifest.write_text(json.dumps(dict(best=bad)))
        with pytest.raises(ValueError, match="export filename"):
            resolve_export_pair(manifest)
    entries["best"]["step"] = 42
    manifest.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="step"):
        resolve_export_pair(manifest)
    with reader.open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="identity"):
        resolve_export_pair(manifest)
