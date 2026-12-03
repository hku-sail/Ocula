"""Three-panel comparison renderer (ocula/visualize.py) and single-video demo CLI (scripts/demo.py)."""

from __future__ import annotations

import json

import av
import numpy as np
import pytest
import torch
from PIL import Image

from ocula.models.geometry import SensorConfig, radial_density, sensor_layout
from ocula.pipeline import OculaPipeline, StepFixation
from ocula.visualize import (
    _draw_source_panel,
    _draw_warp_panel,
    export_comparison,
    render_comparison_frame,
    render_comparison_frames,
    save_gif,
    save_mp4,
)
from scripts import demo


def _write_textured_video(path, *, frames: int = 20, height: int = 96, width: int = 160) -> None:
    """Synthetic RGB video with coloured quadrants and a moving bright block."""
    container = av.open(str(path), "w")
    stream = container.add_stream("mpeg4", rate=30)
    stream.width, stream.height = width, height
    stream.pix_fmt = "yuv420p"
    ys, xs = np.mgrid[0:height, 0:width]
    for idx in range(frames):
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:, :, 0] = ((xs * 255) // width).astype(np.uint8)
        img[:, :, 1] = ((ys * 255) // height).astype(np.uint8)
        img[:, :, 2] = (((xs // 16 + ys // 16) % 2) * 180 + 40).astype(np.uint8)
        bx = 16 + (idx * 5) % (width - 40)
        by = 16 + (idx * 3) % (height - 40)
        img[by : by + 20, bx : bx + 20] = (250, 240, 60)
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def test_render_comparison_frame_dimensions_gaze_overlay_and_warp_difference():
    sensor = SensorConfig(pixels=4096, alpha=0.43, radius=0.1)
    h, w = 96, 160
    ys, xs = np.mgrid[0:h, 0:w]
    arr = np.stack(
        [
            ((xs * 255) // w).astype(np.uint8),
            ((ys * 255) // h).astype(np.uint8),
            (((xs // 12 + ys // 12) % 2) * 200).astype(np.uint8),
        ],
        axis=0,
    )
    frame = torch.from_numpy(arr)
    gaze = (0.25, 0.7)
    layout = sensor_layout((h, w), gaze, True, sensor)
    step = StepFixation(
        step=1,
        episode=0,
        episode_step=1,
        time=0.6,
        fixation=gaze,
        fovea=True,
        reset=False,
        tokens=layout.tokens,
        frame_index=18,
    )
    canvas = render_comparison_frame(frame, layout, step, [(0.5, 0.5)], sensor, panel_width=160)
    assert canvas.mode == "RGB"
    assert canvas.width == 3 * 160 + 2 * 8 and canvas.width % 2 == 0
    assert canvas.height == 36 + 26 + 96 and canvas.height % 2 == 0

    arr_out = np.asarray(canvas)
    y0 = 36 + 26
    left = arr_out[y0:, 0:160]
    middle = arr_out[y0:, 168:328]
    right = arr_out[y0:, 336:496]

    # Gaze overlay visibly marks the fixation point on the left panel.
    raw_rgb = arr.transpose(1, 2, 0)
    gx, gy = round(gaze[0] * 159), round(gaze[1] * 95)
    assert not np.array_equal(
        left[gy - 5 : gy + 6, gx - 5 : gx + 6], raw_rgb[gy - 5 : gy + 6, gx - 5 : gx + 6]
    )
    # Foveated warp differs materially from equal-budget uniform rendering.
    assert np.abs(middle.astype(int) - right.astype(int)).mean() > 5.0

    # Non-foveated layout and Reset badge also render cleanly without error.
    uniform_layout = sensor_layout((h, w), (0.5, 0.5), False, sensor)
    reset_step = StepFixation(0, 0, 0, 0.0, (0.5, 0.5), False, True, uniform_layout.tokens, 0)
    reset_img = render_comparison_frame(
        frame,
        uniform_layout,
        reset_step,
        [],
        sensor,
        panel_width=160,
        show_uniform_grid=False,
        show_warp_boxes=False,
    )
    assert reset_img.size == canvas.size
    panels = np.asarray(reset_img)[y0:]
    np.testing.assert_array_equal(panels[:, 168:328], panels[:, 336:496])


def test_export_mp4_and_gif_are_nonempty_and_decodable(tmp_path, tiny_stack, tiny_predictor):
    _, reader = tiny_stack
    tiny_predictor.initial_read = "centre_warp"
    video = tmp_path / "src.mp4"
    _write_textured_video(video, frames=20)

    pipe = OculaPipeline(
        reader.model,
        reader.processor,
        tiny_predictor,
        runtime="reference",
        frames="0.15s@64",
        episode_frames=2,
    )
    rep = pipe.observe(video)
    out_mp4 = tmp_path / "out/compare.mp4"
    out_gif = tmp_path / "out/compare.gif"
    rendered = export_comparison(rep, out_video=out_mp4, out_gif=out_gif, fps=4.0, panel_width=160)

    assert len(rendered) == len(rep.observations) == 3
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    assert out_gif.is_file() and out_gif.stat().st_size > 0

    with av.open(str(out_mp4)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == "h264"
        assert stream.codec_context.pix_fmt == "yuv420p"
        decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
    assert len(decoded) == len(rendered)
    assert decoded[0].shape == (rendered[0].height, rendered[0].width, 3)

    with Image.open(out_gif) as gif:
        assert gif.format == "GIF"
        assert gif.n_frames == len(rendered)
        assert gif.size == rendered[0].size

    with pytest.raises(ValueError, match="non-empty"):
        save_mp4([], tmp_path / "empty.mp4")
    with pytest.raises(ValueError, match="non-empty"):
        save_gif([], tmp_path / "empty.gif")


def test_demo_cli_mcq_and_open_ended_cpu_smoke(
    tmp_path, tiny_stack, tiny_predictor, monkeypatch, capsys
):
    _, reader = tiny_stack
    tiny_predictor.initial_read = "centre_warp"
    video = tmp_path / "demo_input.mp4"
    _write_textured_video(video, frames=20)

    seen_calls = []

    def fake_from_pretrained(model_id, **kwargs):
        seen_calls.append((model_id, kwargs))
        return OculaPipeline(
            reader.model,
            reader.processor,
            tiny_predictor,
            runtime=kwargs["runtime"],
            frames=kwargs["frames"],
            episode_frames=kwargs["episode_frames"],
        )

    monkeypatch.setattr(demo.OculaPipeline, "from_pretrained", staticmethod(fake_from_pretrained))

    # MCQ mode with 4B shorthand, video, GIF, and JSON export.
    mcq_video = tmp_path / "mp4/mcq.mp4"
    mcq_gif = tmp_path / "gif/mcq.gif"
    mcq_json = tmp_path / "json/mcq.json"
    demo.main(
        [
            "--model",
            "4B",
            "--video",
            str(video),
            "--question",
            "What moves across the frame?",
            "--options",
            "A. yellow square",
            "B. red circle",
            "--frames",
            "0.15s@64",
            "--episode-frames",
            "2",
            "--device",
            "cpu",
            "--runtime",
            "reference",
            "--panel-width",
            "160",
            "--out-video",
            str(mcq_video),
            "--out-gif",
            str(mcq_gif),
            "--out-json",
            str(mcq_json),
        ]
    )
    assert seen_calls[0][0] == "Ocula-ASP/Ocula-Qwen3-VL-4B"
    mcq_payload = json.loads(mcq_json.read_text(encoding="utf-8"))
    assert mcq_payload["mode"] == "mcq"
    assert mcq_payload["answer"] in ("A", "B")
    assert set(mcq_payload["option_logp_exact"]) == {"A", "B"}
    assert len(mcq_payload["fixations"]) == 3
    assert mcq_video.stat().st_size > 0 and mcq_gif.stat().st_size > 0

    # Open-ended mode (no --options) with max-new-tokens and JSON + GIF export.
    open_gif = tmp_path / "open.gif"
    open_json = tmp_path / "open.json"
    chosen = mcq_payload["options"][mcq_payload["option_labels"].index(mcq_payload["answer"])]
    assert f"Answer (mcq): {chosen}" in capsys.readouterr().out
    demo.main(
        [
            "--model",
            "8B",
            "--video",
            str(video),
            "--question",
            "Describe the clip.",
            "--max-new-tokens",
            "3",
            "--frames",
            "0.15s@64",
            "--episode-frames",
            "2",
            "--device",
            "cpu",
            "--runtime",
            "reference",
            "--panel-width",
            "160",
            "--out-gif",
            str(open_gif),
            "--out-json",
            str(open_json),
        ]
    )
    assert seen_calls[1][0] == "Ocula-ASP/Ocula-Qwen3-VL-8B"
    open_payload = json.loads(open_json.read_text(encoding="utf-8"))
    assert open_payload["mode"] == "open"
    assert open_payload["option_logp_exact"] is None
    assert isinstance(open_payload["token_ids"], list) and len(open_payload["token_ids"]) <= 3
    assert open_gif.stat().st_size > 0
    assert "Answer (open):" in capsys.readouterr().out
    # render_comparison_frames also accepts GazeOutput directly.
    out = fake_from_pretrained("8B", runtime="reference", frames="0.15s@64", episode_frames=2)(
        video, "Describe."
    )
    assert len(render_comparison_frames(out, panel_width=160)) == 3


@pytest.mark.parametrize(("height", "width", "panel"), [(121, 73, 77), (33, 289, 99), (127, 3, 95)])
def test_odd_aspects_encode_yuv420p(tmp_path, height, width, panel):
    sensor = SensorConfig(pixels=1024)
    layout = sensor_layout((height, width), (0.5, 0.5), False, sensor)
    step = StepFixation(0, 0, 0, 0.0, layout.gaze, False, True, layout.tokens, 0)
    canvas = render_comparison_frame(
        torch.zeros(3, height, width, dtype=torch.uint8),
        layout,
        step,
        [],
        sensor,
        panel_width=panel,
    )
    assert all(size % 2 == 0 for size in canvas.size)
    assert canvas.height - 62 <= panel * 2
    for name, image in [
        ("render", canvas),
        ("odd", canvas.crop((0, 0, canvas.width - 1, canvas.height - 1))),
    ]:
        path = save_mp4([image], tmp_path / name / "clip.mp4")
        with av.open(str(path)) as video:
            (frame,) = video.decode(video=0)
            assert frame.format.name == "yuv420p"
            assert frame.width % 2 == frame.height % 2 == 0
            assert frame.width == image.width + image.width % 2
            assert frame.height == image.height + image.height % 2


def test_source_overlay_matches_cauchy_scale_and_pixel_cells():
    size_hw = (101, 211)
    width, height = 213, 103
    sensor = SensorConfig(pixels=4096)
    gaze = ((177.5 / width), (81.5 / height))
    step = StepFixation(1, 0, 1, 0.2, gaze, True, False, 4, 0)
    frame = torch.zeros(3, *size_hw, dtype=torch.uint8)
    history = [(0.0, 0.25)]
    pixels = np.asarray(_draw_source_panel(frame, step, history, sensor, (width, height)))
    # Normalized gaze designates the source pixel cell containing the gaze.
    ys, xs = np.where((pixels == 255).all(axis=-1))
    assert (xs.min() + xs.max()) / 2 == 177
    assert (ys.min() + ys.max()) / 2 == 81
    assert pixels[int(0.25 * height), 0, 0] > 0
    scale = radial_density(size_hw, gaze, sensor).scale
    rx = scale * width / size_hw[1]
    ry = scale * height / size_hw[0]
    ring = (pixels[:, :, 0] > 200) & (pixels[:, :, 1] > 160) & (pixels[:, :, 2] < 100)
    ys, xs = np.where(ring)
    np.testing.assert_allclose((xs.min(), xs.max()), (177 - rx, 177 + rx), atol=1)
    np.testing.assert_allclose((ys.min(), ys.max()), (81 - ry, 81 + ry), atol=1)


def test_demo_resolves_local_model(tmp_path):
    path = tmp_path / "local 4B"
    path.mkdir()
    assert demo.resolve_model_arg(str(path)) == str(path)


def test_patch_footprint_density_outlines_the_corresponding_warped_cell():
    h, w = 101, 211
    sensor = SensorConfig(pixels=8192, alpha=0.43)
    layout = sensor_layout((h, w), (0.82, 0.21), True, sensor)
    pw, ph = 209, 98
    panel = np.asarray(
        _draw_warp_panel(torch.zeros(3, h, w, dtype=torch.uint8), layout, (pw, ph), show_boxes=True)
    )
    boxes = layout.patch_boxes()
    most_dense = np.argmin(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1))
    # Locate this source footprint on the output image from its first sample.
    first = layout._patch_samples()[most_dense, :, 0, 0]
    (ry,), (rx,) = np.where(np.all(layout.samples == first[:, None, None], axis=0))
    ow, oh = layout.samples.shape[2], layout.samples.shape[1]
    x0 = int(np.ceil(rx * pw / ow - 0.5))
    y0 = int(np.ceil(ry * ph / oh - 0.5))
    assert tuple(panel[y0, x0]) == (225, 159, 62)
    assert tuple(panel[y0 + 1, x0 + 1]) == (0, 0, 0)


@pytest.mark.parametrize(("gaze", "xy"), [((1.0, 0.0), (78, 0)), ((-0.1, 1.2), (0, 56))])
def test_source_fixation_clips_to_frame(gaze, xy):
    sensor = SensorConfig(pixels=1024)
    step = StepFixation(1, 0, 1, 0.2, gaze, False, False, 4, 0)
    frame = torch.zeros(3, 57, 79, dtype=torch.uint8)
    panel = _draw_source_panel(frame, step, [], sensor, (79, 57))
    assert panel.getpixel(xy) == (255, 255, 255)
