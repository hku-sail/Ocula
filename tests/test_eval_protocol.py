"""The Core8 evaluation protocol (ocula.data.eval_protocol): rosters and denominators, the strict
source clock, frame sampling, native pairs and media access."""

import copy
import itertools
import json
import math
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from ocula.data import eval_protocol
from ocula.data.eval_protocol import (
    decodable,
    decoded_frames,
    fixed_denominator_summary,
    legal_frames,
    local_media,
    pair_clip,
    parse_frames,
    sample_frames,
    sampling_receipt,
    shrink_short_side,
    uniform_indices,
    validate_manifest,
    validate_scores,
)
from ocula.data.source_cutoff import CONVENTION, CUT_SCHEMA, INDEX_BASIS
from tests.fakes import cohort


def test_failed_question_keeps_official_denominator_and_category():
    rows = [dict(uid="q0", correct=1.0, visual_tokens=8, bench="b", video="v", seconds=1.0)]
    result = fixed_denominator_summary(rows, cohort())
    assert result["overall"] == dict(n=2, answered=1, acc=50.0)
    assert result["answered_only_acc"] == 100.0 and not result["complete"]
    assert result["category"]["hard"] == dict(n=1, answered=0, acc=0.0)
    assert result["coverage"]["missing_question_uids"] == ["q1"]
    empty = fixed_denominator_summary([], cohort())
    assert empty["overall"]["acc"] == 0 and empty["tokens"] is None


def test_duplicate_and_unknown_predictions_are_rejected():
    row = dict(uid="q0", correct=1, visual_tokens=8, bench="b", video="v", seconds=1)
    for rows in ([row, row], [dict(row, uid="unknown")]):
        with pytest.raises(ValueError):
            fixed_denominator_summary(rows, cohort())


def test_manifest_rejects_duplicate_ids():
    good = cohort()
    validate_manifest(good)
    with pytest.raises(ValueError, match="duplicate evaluation unit"):
        validate_manifest(good + good)
    bad = copy.deepcopy(good)
    bad[0]["records"][1]["question_uid"] = "q0"
    with pytest.raises(ValueError, match="duplicate question"):
        validate_manifest(bad)


def test_manifest_rejects_question_windows():
    windowed = cohort()
    windowed[0]["window"] = [12.0, 30.0]
    with pytest.raises(ValueError, match="question windows are not supported"):
        validate_manifest(windowed)


def test_the_demo_manifest_is_valid_and_names_the_bundled_clip():
    # docs/reproduction.md §4 scores it to check an installation.
    repo = Path(__file__).resolve().parents[1]
    lines = (repo / "assets/demo_manifest.jsonl").read_text().splitlines()
    videos = [json.loads(line) for line in lines if line]
    validate_manifest(videos)
    assert [video["media"] for video in videos] == ["assets/demo.mp4"]
    assert (repo / "assets/demo.mp4").is_file()


def test_complete_scores_require_full_finite_roster():
    records = cohort()[0]["records"]
    rows = [dict(uid=f"q{i}", correct=1.0, logp=-0.2, visual_tokens=8) for i in range(2)]
    validate_scores(rows, records)
    for bad in (rows[:1], rows + rows[:1], [dict(rows[0], logp=math.nan), rows[1]]):
        with pytest.raises(ValueError):
            validate_scores(bad, records)


@pytest.mark.parametrize("future", [math.nextafter(1.0, math.inf), 1.0000000005])
def test_the_clock_never_admits_a_frame_just_after_its_tick(future):
    pts = [0.0, 0.5, future, 1.1]
    indices = sample_frames(pts, list(range(len(pts))), "1s@64")
    assert indices == [0, 1]
    receipt = sampling_receipt(pts, list(range(len(pts))), indices, "1s@64")
    assert receipt["temporal_protocol_revision"] == "half_open_strict_clock_v2"
    assert receipt["selected_pts"] == [0.0, 0.5]
    assert receipt["candidates_before_cap"] == 2


def test_single_legal_source_frame_survives_a_slow_sampling_clock():
    assert sample_frames([0.0], [0], "4.8s@64") == [0]


def test_sampling_receipt_exposes_retrospective_clock_thinning():
    pts = [k / 10 for k in range(101)]
    legal = list(range(len(pts)))
    indices = sample_frames(pts, legal, "0.1s@4")
    receipt = sampling_receipt(pts, legal, indices, "0.1s@4")
    assert receipt["cap_applied"] and receipt["candidates_before_cap"] == 101
    assert receipt["selected_indices"] == indices and len(indices) == 4
    assert receipt["interval_seconds_min_median_max"][0] > 3
    assert not receipt["causal_unknown_horizon_clock"]
    with pytest.raises(ValueError, match="no decodable frames"):
        sample_frames(pts, [], "4")
    for spec in ["nans@16", "infs@16"]:
        with pytest.raises(ValueError):
            parse_frames(spec)


def test_strict_perception_preflight_requires_review_even_for_no_cut():
    videos = cohort()
    videos[0].update(bench="perception_test", video_id="video_1")
    with pytest.raises(ValueError, match="need a frame_cut"):
        validate_manifest(videos)
    videos[0]["frame_cut"] = dict(
        schema=CUT_SCHEMA,
        index_basis=INDEX_BASIS,
        convention=CONVENTION,
        stop_exclusive=-1,
        mapping_sha256="a" * 64,
        video_id="video_1",
    )
    validate_manifest(videos)


def test_uniform_indices():
    assert uniform_indices(5, 8) == [0, 1, 2, 3, 4]
    picked = uniform_indices(1000, 128)
    assert len(picked) == 128 and picked[0] == 0 and picked[-1] == 999
    assert all(b > a for a, b in itertools.pairwise(picked))
    assert len(set(uniform_indices(130, 128))) == 128


def test_pair_reads_are_numbered_and_timed_by_their_source_frames():
    frames = [torch.full((3, 4, 4), k, dtype=torch.uint8) for k in range(3)]
    pts = [0.1 * i for i in range(40)]
    native = pair_clip(frames, pts, [0, 9, 18], [])
    assert native.numbers == [0, 18] and native.stamps == [pts[9], pts[18]]
    assert [f[:, 0, 0, 0].tolist() for f in native.frames] == [[0, 1], [2, 2]]


def test_sample_frames_clock_and_cap():
    pts = [k / 30 for k in range(300)]  # 10 s at 30 fps
    legal = list(range(300))
    clock = sample_frames(pts, legal, "0.3s@256")
    assert len(clock) == 34 and clock[0] == 0
    assert all(abs(pts[b] - pts[a] - 0.3) < 0.04 for a, b in itertools.pairwise(clock))
    capped = sample_frames(pts, legal, "0.1s@16")
    assert len(capped) == 16 and capped[0] == 0
    assert sample_frames(pts, legal, "16") == uniform_indices(300, 16)


def test_local_media_extracts_zip_member(tmp_path):
    archive = tmp_path / "videos.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_BZIP2) as handle:
        handle.writestr("videos/v.mp4", b"payload")
    with local_media(f"zip:{archive}::videos/v.mp4") as path:
        assert Path(path).read_bytes() == b"payload"
    assert not os.path.exists(path)
    with local_media(str(archive)) as path:
        assert path == str(archive)
    with local_media("zip:videos.zip::videos/v.mp4", media_root=tmp_path) as path:
        assert Path(path).read_bytes() == b"payload"
    with local_media("videos.zip", media_root=tmp_path) as path:
        assert path == str(archive)


def test_decodable_skips_preroll():
    assert decodable([-0.35, -0.02, 0.0, 0.04, 0.08]) == [2, 3, 4]


def test_legal_frames_keep_the_cut_and_the_decoded_fallback_reads_only_its_prefix(monkeypatch):
    pts = [i / 10 for i in range(10)]
    cut = dict(required=True, stop_exclusive=4)
    monkeypatch.setattr(eval_protocol, "inspect_video", lambda media: dict(pts=pts))
    monkeypatch.setattr(eval_protocol, "resolve_frame_cut", lambda media, contract: cut)
    monkeypatch.setattr(eval_protocol, "cut_legal_indices", lambda p, legal, c: legal[:4])
    assert legal_frames("v", dict(frame_cut={})) == (pts, [0, 1, 2, 3], cut)
    assert legal_frames("v", {}) == (pts, list(range(10)), None)
    limits = []

    def outputs(media, *, frame_limit):
        limits.append(frame_limit)
        return set(pts[:3] + pts[5:])  # the decoder cannot reintroduce post-cut frames

    monkeypatch.setattr(eval_protocol, "output_pts", outputs)
    assert decoded_frames("v", pts, [0, 1, 2, 3], cut) == [0, 1, 2]
    assert decoded_frames("v", pts, list(range(10)), None) == [0, 1, 2, 5, 6, 7, 8, 9]
    assert limits == [4, None]


def test_input_resolution():
    frame = np.full((1080, 1920, 3), 90, np.uint8)
    small = shrink_short_side(frame, 360)
    assert small.shape == (360, 640, 3) and int(small.mean()) == 90
    assert shrink_short_side(frame, 2160) is frame and shrink_short_side(frame, None) is frame
