"""The exact replay export (scripts/export_gaze.py) matches the shared loop's allowed frames
and resets."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import scripts.export_gaze as export
from ocula.data.acquisition import Clip
from ocula.data.labels import GazeLabel
from ocula.models.geometry import SensorConfig
from scripts.evaluate import replay_placements
from tests.fakes import frames, warp_predictor


def args(**updates):
    values = dict(frames="0.3s@16", chunk=3, shared_input_short_side=None, media_root=None)
    return SimpleNamespace(**{**values, **updates})


def test_perception_export_rejects_missing_cut_contract_before_decode(monkeypatch):
    monkeypatch.setattr(
        export, "local_media", lambda p, media_root=None: pytest.fail("must validate before media")
    )
    with pytest.raises(ValueError, match="explicit frame_cut review"):
        export.export_video(None, dict(bench="perception_test", media="v"), args())


def test_export_rejects_a_question_window_before_decode(monkeypatch):
    monkeypatch.setattr(
        export, "local_media", lambda p, media_root=None: pytest.fail("must validate before media")
    )
    video = dict(bench="hdepic", video_id="v", media="v", window=[12.0, 30.0])
    with pytest.raises(ValueError, match="question windows are not supported"):
        export.export_video(None, video, args())


def test_exact_export_matches_sampled_frames_and_uniform_episode_boundaries(monkeypatch):
    pts = [i / 30 for i in range(1200)]
    legal = list(range(len(pts)))
    wanted = export.sample_frames(pts, legal, "0.3s@16")
    firsts, seconds = wanted[0::2], wanted[1::2]
    decoded, calls = [], []

    def decode(media, rows):
        decoded.extend(row["frame_index"] for row in rows)
        return {
            r["frame_index"]: Image.fromarray(np.full((40, 80, 3), 7, dtype=np.uint8)) for r in rows
        }

    monkeypatch.setattr(export, "decode_grouped", decode)

    class Predictor:
        decode_mode, nominal_dt, initial_read = "greedy", 0.6, "uniform"

        def rollout(self, frames, stamps, *, mode):
            calls.append((stamps, [tuple(f.shape) for f in frames]))
            assert mode == "greedy"
            return SimpleNamespace(
                actions=[SimpleNamespace(fixation=torch.tensor([0.25, 0.75])) for _ in frames[1:]],
                encoder_calls=len(frames),
            )

    result = export.shared_loop_rollouts(Predictor(), "v", pts, legal, args())
    assert decoded == wanted  # no hidden dense-clock observations despite the cap
    assert [stamps for stamps, _ in calls] == [
        [pts[i] for i in seconds[j : j + 3]] for j in range(0, len(seconds), 3)
    ]
    assert all(shape == (2, 3, 40, 80) for _, shapes in calls for shape in shapes)
    assert result["predictor_observations"] == result["encoder_calls"] == 8
    assert result["uniform_episode_frames"] == firsts[::3]
    assert set(map(int, result["frames"])) == set(firsts)
    labels = {i: GazeLabel.from_json(result["frames"][str(i)]) for i in firsts}
    clip = Clip([torch.zeros(2, 3, 40, 80)] * 8, [pts[i] for i in seconds], firsts, [])
    place = replay_placements(
        {("b", "v"): labels}, SensorConfig(), initial_read="uniform", episode_frames=3
    )
    layouts, _ = place(clip, dict(video=["b", "v"]))
    assert [layout.fovea for layout in layouts] == [
        False,
        True,
        True,
        False,
        True,
        True,
        False,
        True,
    ]
    assert result["sampling"]["selected_indices"] == wanted
    assert result["source_frames"] == 16 and result["reader_frames"] == 8
    assert result["observation_unit"] == "native_pair" and not result["odd_tail_repeated"]


def test_exact_singleton_tail_does_not_invent_a_predictor_decision(monkeypatch):
    monkeypatch.setattr(
        export,
        "decode_grouped",
        lambda m, rows: {r["frame_index"]: Image.new("RGB", (40, 40)) for r in rows},
    )

    class Predictor:
        decode_mode, nominal_dt, initial_read = "greedy", 0.6, "uniform"

        def rollout(self, frames, stamps, **options):
            assert len(frames) == 3
            return SimpleNamespace(
                actions=[SimpleNamespace(fixation=torch.tensor([0.5, 0.5]))] * 2, encoder_calls=3
            )

    pts = [0.0] + [0.3 * k - 0.01 for k in range(1, 14)]  # 14 frames: 7 pairs, episodes 3, 3, 1
    result = export.shared_loop_rollouts(Predictor(), "v", pts, list(range(14)), args())
    assert result["frames"]["12"] == dict(g=1.0)
    assert result["rollouts"] == 2 and result["encoder_calls"] == 6


@pytest.mark.parametrize("spec", ["8", "0.6s@8"])
def test_exact_export_rejects_another_clock(spec):
    predictor = SimpleNamespace(nominal_dt=0.6)
    with pytest.raises(ValueError, match="exact shared-loop replay"):
        export.shared_loop_rollouts(predictor, "v", [0.0, 1.0], [0, 1], args(frames=spec))


def export_main(tmp_path, monkeypatch, export_video, *, video=None, **fields):
    """export.main on a one-video manifest, with a greedy uniform-reset Predictor (changed by
    `fields`) and the video's rollout stubbed."""
    manifest, checkpoint, output = [tmp_path / name for name in ("m.jsonl", "c.pt", "gz.jsonl")]
    manifest.write_text(json.dumps(video or dict(bench="b", video_id="v", parent="p")) + "\n")
    checkpoint.write_bytes(b"fixture")
    argv = ["export", "--weights", "unused", "--checkpoint", str(checkpoint)]
    argv += ["--manifest", str(manifest), "--frames", "0.6s@8", "--out", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(export, "init_distributed", lambda: (0, 1, torch.device("cpu")))
    predictor = torch.nn.Identity()
    predictor.contract = dict
    predictor.encoder = SimpleNamespace(sensor=SensorConfig())
    defaults = dict(nominal_dt=0.6, initial_read="uniform", decode_mode="greedy")
    for name, value in {**defaults, **fields}.items():
        setattr(predictor, name, value)
    monkeypatch.setattr(export, "load_predictor", lambda *a: predictor)
    monkeypatch.setattr(export, "export_video", export_video)
    export.main()
    return output


def test_partial_export_preserves_failure_evidence_and_exits_nonzero(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("missing original frame")

    with pytest.raises(SystemExit, match="incomplete gaze export"):
        export_main(tmp_path, monkeypatch, fail)
    assert (tmp_path / "gz.jsonl").read_text() == ""
    assert json.loads((tmp_path / "gz.failures.json").read_text())[0]["video"] == "v"


def test_export_rows_record_the_checkpoints_decoder(tmp_path, monkeypatch):
    output = export_main(
        tmp_path,
        monkeypatch,
        lambda *a: dict(frames={}),
        decode_mode="ranked_ior",
        ior_dwell=2,
        ior_radius=0.2,
    )
    (row,) = [json.loads(line) for line in output.read_text().splitlines()]
    assert row["mode"] == "ranked_ior" and row["decoder_contract"] == dict(dwell=2, radius=0.2)


@pytest.mark.parametrize("count,chunk,expected_calls", [(7, 3, 3), (5, 3, 3)])
def test_native_pair_export_centre_reset_and_odd_tail(monkeypatch, count, chunk, expected_calls):
    monkeypatch.setattr(
        export,
        "decode_grouped",
        lambda media, rows: {
            row["frame_index"]: Image.new("RGB", (40, 40), color=(row["frame_index"], 0, 0))
            for row in rows
        },
    )
    seen = []

    class Predictor:
        decode_mode, nominal_dt, initial_read = "ranked_ior", 0.5, "centre_warp"

        def rollout(self, views, stamps, *, mode):
            seen.extend(views)
            assert mode == "ranked_ior"
            return SimpleNamespace(
                actions=[SimpleNamespace(fixation=torch.tensor([0.2, 0.7])) for _ in views[1:]],
                encoder_calls=len(views),
            )

    result = export.shared_loop_rollouts(
        Predictor(),
        "v",
        [k * 0.25 for k in range(count)],
        list(range(count)),
        args(frames=f".25s@{count}", chunk=chunk),
    )
    assert result["odd_tail_repeated"] and result["uniform_episode_frames"] == []
    assert result["initial_read"] == "centre_warp"
    assert result["encoder_calls"] == expected_calls
    assert all(row["g"] == 0.0 for row in result["frames"].values())
    assert result["frames"]["0"] == dict(g=0.0, x=0.5, y=0.5)
    if count == 7:
        assert result["frames"]["6"] == dict(g=0.0, x=0.5, y=0.5)
        assert result["reset_episode_frames"] == [0, 6]
    else:
        assert torch.equal(seen[-1][0], seen[-1][1])
        assert result["frames"]["4"]["x"] == pytest.approx(0.2)


def test_real_native_pair_export_matches_direct_loop_across_reset(monkeypatch):
    model = warp_predictor()
    count = 35
    source = frames(count, height=40, width=80)
    pts = [k * 0.25 for k in range(count)]
    model.nominal_dt = 0.5
    monkeypatch.setattr(
        export,
        "decode_grouped",
        lambda media, rows: {
            row["frame_index"]: Image.fromarray(source[row["frame_index"]].permute(1, 2, 0).numpy())
            for row in rows
        },
    )
    options = args(frames=f".25s@{count}", chunk=16)
    result = export.shared_loop_rollouts(model, "v", pts, list(range(count)), options)
    clip = export.pair_clip(source, pts, list(range(count)), [])
    assert result["reset_episode_frames"] == [0, 32]
    for start in (0, 16):
        direct = model.rollout(
            clip.frames[start : start + 16], clip.stamps[start : start + 16], mode="ranked_ior"
        )
        for number, step in zip(clip.numbers[start : start + 16], direct.steps, strict=True):
            row = result["frames"][str(number)]
            assert row["g"] == 0.0 and step.fovea
            assert [row["x"], row["y"]] == list(step.fixation)


@pytest.mark.parametrize("parent", [{}, {"parent": None}, {"parent": " "}])
def test_export_uses_evaluation_parent_fallback(tmp_path, monkeypatch, parent):
    video = dict(bench="bench", video_id="clip", **parent)
    output = export_main(tmp_path, monkeypatch, lambda *_: dict(frames={}), video=video)
    assert json.loads(output.read_text())["parent"] == "bench:clip"
