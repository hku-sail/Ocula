"""The vision tower on the native lattice of a read, on a tiny real Qwen3-VL (fp32, CPU)."""

import numpy as np
import torch

from ocula.models.geometry import (
    SensorConfig,
    lattice_twin,
    render,
    sensor_layout,
    uniform_raster,
)
from ocula.models.qwen3 import NATIVE_PAIR, FoveatedEncoder
from ocula.models.tower import TOWER_VERSION, FoveatedTower, frame_geometry
from tests.fakes import frames

SENSOR = SensorConfig(pixels=16384, alpha=0.43, radius=0.10)


def hw(image: torch.Tensor) -> tuple[int, int]:
    height, width = image.shape[-2:]
    return height, width


def native(model, processor, frames, layouts):
    """The unmodified tower on the processor's video inputs of the uniform rasters."""
    views = [uniform_raster(f, lay).permute(1, 2, 0).numpy() for f, lay in zip(frames, layouts)]
    batch = processor.video_processor(
        videos=[np.stack([v, v]) for v in views],
        do_resize=False,
        do_sample_frames=False,
        return_tensors="pt",
    )
    taps = {}
    handles = [
        block.register_forward_hook(lambda _m, _i, out, k=k: taps.__setitem__(k, out))
        for k, block in enumerate(model.model.visual.blocks)
    ]
    with torch.no_grad():
        embeds, deepstack = model.model.visual(
            batch["pixel_values_videos"], grid_thw=batch["video_grid_thw"]
        )
    for handle in handles:
        handle.remove()
    return embeds, deepstack, taps, batch["pixel_values_videos"]


def test_a_uniform_read_is_the_native_tower_at_every_output(tiny_qwen):
    model, processor = tiny_qwen
    tower = FoveatedTower(model.model.visual)
    images = [frames(1, 150, 260, seed=0)[0], frames(1, 150, 260, seed=1)[0]]
    layouts = [sensor_layout(hw(f), (0.5, 0.5), False, SENSOR) for f in images]
    embeds, deepstack, taps, pixel_values = native(model, processor, images, layouts)
    patches = torch.cat([render(f, lay) for f, lay in zip(images, layouts)])
    torch.testing.assert_close(
        patches, pixel_values.view(-1, 3, 2, 16, 16)[:, :, 0], rtol=0, atol=0
    )
    with torch.no_grad():
        out = tower(patches, tower.geometry(layouts), taps=(0, 2), second=patches)
    torch.testing.assert_close(out.embeds, embeds, atol=1e-5, rtol=0)
    for ours, theirs in zip(out.deepstack, deepstack, strict=True):
        torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=0)
    for block in (0, 2):
        torch.testing.assert_close(out.taps[block], taps[block], atol=1e-5, rtol=0)


def test_a_foveated_read_is_placed_on_its_lattice(tiny_qwen):
    model, _ = tiny_qwen
    tower = FoveatedTower(model.model.visual)
    read = sensor_layout((150, 260), (0.3, 0.6), True, SENSOR)
    geometry = tower.geometry([read])
    native_read = tower.geometry([sensor_layout((150, 260), (0.3, 0.6), False, SENSOR)])
    assert torch.equal(geometry.rope, native_read.rope)
    np.testing.assert_allclose(geometry.rope.numpy(), np.round(geometry.rope.numpy()), atol=1e-6)


def test_patches_sit_at_their_rectangle_midpoints():
    read = sensor_layout((480, 854), (0.3, 0.6), True, SENSOR)
    rows, cols = read.grid
    twin = lattice_twin(read)
    boxes = twin.patch_boxes()
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    geometry = frame_geometry(twin, 48)
    np.testing.assert_array_equal(
        geometry["rope"], np.stack([2 * rows * cy / 480 - 0.5, 2 * cols * cx / 854 - 0.5], -1)
    )
    np.testing.assert_allclose(geometry["ape"].sum(1), 1.0, atol=1e-9)


def test_frames_are_separate_attention_segments(tiny_qwen):
    model, _ = tiny_qwen
    tower = FoveatedTower(model.model.visual)
    images = [frames(1, 150, 260, seed=4)[0], frames(1, 120, 120, seed=5)[0]]
    layouts = [sensor_layout(hw(f), (0.3, 0.7), True, SENSOR) for f in images]
    with torch.no_grad():
        patches = torch.cat([render(f, lay) for f, lay in zip(images, layouts)])
        joint = tower(patches, tower.geometry(layouts), second=patches)
        alone = []
        for f, lay in zip(images, layouts):
            single = render(f, lay)
            alone.append(tower(single, tower.geometry([lay]), second=single))
    torch.testing.assert_close(
        joint.embeds, torch.cat([a.embeds for a in alone]), atol=1e-5, rtol=0
    )


def test_the_embeddings_move_continuously_with_the_gaze(tiny_qwen):
    model, _ = tiny_qwen
    tower = FoveatedTower(model.model.visual)
    source = frames(1, 150, 260, seed=7)[0]

    def embeds(x):
        layout = sensor_layout(hw(source), (x, 0.6), True, SENSOR)
        with torch.no_grad():
            patches = render(source, layout)
            return tower(patches, tower.geometry([layout]), second=patches).embeds

    base = embeds(0.3)
    coarse, fine = (float((embeds(0.3 + eps) - base).abs().max()) for eps in (1e-3, 1e-5))
    assert fine < coarse / 20


def test_the_encoder_records_the_sensor_and_the_tower(tiny_qwen):
    model, _ = tiny_qwen
    tower = FoveatedTower(model.model.visual)
    identity = FoveatedEncoder(model, tower, SENSOR, weights_id="tiny").identity()
    assert tower.identity() == dict(tower=TOWER_VERSION, pe=None)
    assert identity["sensor"] == dict(pixels=16384, alpha=0.43, radius=0.10)
    assert identity["tower"] == tower.identity() and identity["pe_id"] is None


def test_a_native_pair_of_equal_frames_is_exactly_the_repeated_frame(tiny_stack):
    encoder, _ = tiny_stack
    assert encoder.identity()["observation_unit"] == NATIVE_PAIR
    first, second = frames(2)
    gaze = torch.tensor([0.3, 0.6])
    layout = encoder.layout(tuple(first.shape[-2:]), gaze, True)
    tower, inputs = encoder.tower, []
    hook = tower.visual.blocks[0].register_forward_pre_hook(
        lambda _module, args: inputs.append(args[0].clone())
    )
    with torch.no_grad():
        copied = encoder.encode(torch.stack([first, first]), gaze, True)
        repeated = tower.stem(render(first, layout).flatten(1).float())
        expected = repeated + tower.positions(tower.geometry([layout]))
    hook.remove()
    assert torch.equal(inputs[0], expected.to(inputs[0].dtype))  # the frame's own stem
    moving = encoder.encode(torch.stack([first, second]), gaze, True)
    assert not torch.equal(copied.deep, moving.deep)


def test_the_pair_stem_is_both_temporal_slices_of_the_patch_embedding(tiny_qwen):
    model, _ = tiny_qwen
    tower = FoveatedTower(model.model.visual)
    first, second = frames(2)
    layout = sensor_layout(tuple(first.shape[-2:]), [0.5, 0.5], False, SENSOR)
    a, b = render(first, layout), render(second, layout)
    weight = model.model.visual.patch_embed.proj.weight.detach().float()  # (D, C, T, P, P)
    bias = model.model.visual.patch_embed.proj.bias.detach().float()
    expected = (
        torch.einsum("dcpq,ncpq->nd", weight[:, :, 0], a.float())
        + torch.einsum("dcpq,ncpq->nd", weight[:, :, 1], b.float())
        + bias
    )
    inputs = []
    hook = tower.visual.blocks[0].register_forward_pre_hook(
        lambda _module, args: inputs.append(args[0].clone())
    )
    geometry = tower.geometry([layout])
    with torch.no_grad():
        tower(a, geometry, second=b)
        expected = expected + tower.positions(geometry)
    hook.remove()
    torch.testing.assert_close(inputs[0], expected.to(inputs[0].dtype), rtol=1e-4, atol=1e-4)
