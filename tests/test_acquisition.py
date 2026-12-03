"""Acquisition plans: the fixed source clock, causal frame choice, decoding and frozen identities;
the reader and shared observation clocks of a manifest, and the clock report."""

import copy
import json
import math
from typing import Any

import numpy as np
import pytest
import torch

from ocula.data.acquisition import (
    LEGACY_TEMPORAL_PROTOCOL,
    MANIFEST_SCHEMA,
    TEMPORAL_PROTOCOL,
    AcquisitionConfig,
    clock_contract,
    contract_hash,
    load_acquisition_entry,
    load_acquisition_manifest,
    load_acquisition_window,
    make_acquisition_plan,
    media_identity,
    plan_episode_acquisition,
    resolve_media,
    validate_acquisition_entry,
)
from ocula.data.source_clock import select_frames
from tests.fakes import write_video


def clock(seconds=3, hz=30) -> dict[str, Any]:
    return dict(pts=[i / hz for i in range(int(seconds * hz))], width=32, height=32)


def reference(seconds: float = 3, start: float = 0):
    return dict(
        legal_start_sec=start,
        legal_end_sec=seconds,
        query_time_sec=seconds - 1 / 30,
        frame_stop_exclusive=int(seconds * 30),
    )


def test_fixed_clock_actual_pts_reader_clock_and_no_endpoint_append():
    plan = make_acquisition_plan(clock(), reference(), AcquisitionConfig(reader_stride=4))
    assert plan["acquisition_frames"] == 10
    assert plan["reader_indices"] == [0, 4, 8]
    np.testing.assert_allclose(plan["requested_times"], np.arange(10) * 0.3)
    assert plan["reader_timestamps"] == [plan["selected"][i]["pts"] for i in [0, 4, 8]]
    assert plan["reader_frames"] == 3 and plan["discarded_reader_frames"] == 7
    assert plan["all_observations_chargeable"]
    assert all(row["pts"] <= row["requested"][0] for row in plan["selected"])
    assert plan["selected"][-1]["pts"] < reference()["query_time_sec"]


def test_recording_phase_is_stable_across_reference_windows():
    config = AcquisitionConfig(reader_stride=4)
    full = make_acquisition_plan(clock(6), reference(6), config)
    partial = make_acquisition_plan(clock(6), reference(6, start=2), config)
    assert set(partial["reader_timestamps"]) == {t for t in full["reader_timestamps"] if t >= 2}
    assert partial["observation_ticks"][0] == 7
    assert partial["reader_indices"][0] == 1


def test_capacity_rejects_without_stretching_or_truncating_reference():
    with pytest.raises(ValueError, match="observation_capacity_exceeded"):
        make_acquisition_plan(clock(), reference(), AcquisitionConfig(max_observations=9))
    with pytest.raises(ValueError, match="reader_capacity_exceeded"):
        make_acquisition_plan(clock(), reference(), AcquisitionConfig(max_reader_frames=2))


def test_sparse_source_cannot_supply_dense_observations():
    sparse = clock(hz=1)
    ref = dict(legal_start_sec=0, legal_end_sec=3, query_time_sec=2, frame_stop_exclusive=3)
    with pytest.raises(ValueError, match="source_cadence_insufficient"):
        make_acquisition_plan(sparse, ref)
    with pytest.raises(ValueError, match="source_frame_too_old"):
        make_acquisition_plan(
            clock(hz=5), dict(ref, frame_stop_exclusive=15), AcquisitionConfig(max_frame_age=0.01)
        )


def test_official_cut_and_negative_preroll_are_respected():
    source: dict[str, Any] = dict(pts=[i / 30 - 1 for i in range(180)], width=32, height=32)
    ref = dict(legal_start_sec=0, legal_end_sec=2, query_time_sec=59 / 30, frame_stop_exclusive=90)
    plan = make_acquisition_plan(source, ref)
    assert all(30 <= row["frame_index"] < 90 and 0 <= row["pts"] < 2 for row in plan["selected"])
    altered = copy.deepcopy(source)
    altered["pts"][90:] = [value + 100 for value in altered["pts"][90:]]
    assert make_acquisition_plan(altered, ref)["selected"] == plan["selected"]


def episode(tmp_path) -> dict[str, Any]:
    path = tmp_path / "video.mp4"
    write_video(path, 90)
    media = dict(video_path=str(path))
    records = [
        dict(
            question_uid="q1",
            question_role="train",
            query_time_sec=89 / 30,
            question="What happened?",
        )
    ]
    return dict(
        source="test",
        video_id="video",
        parent="recording:one",
        media=media,
        media_identity=media_identity(media),
        plan=reference(),
        records=records,
    )


def test_loader_decodes_source_and_preserves_reader_timestamp_mapping(tmp_path):
    original = episode(tmp_path)
    entry = plan_episode_acquisition(original)
    clip = load_acquisition_entry(entry)
    assert len(clip.frames) == 10 and len(clip.stamps) == len(clip.numbers)
    assert all(tuple(frame.shape) == (3, 32, 32) for frame in clip.frames)
    assert clip.records == original["records"]
    plan = entry["plan"]
    assert clip.stamps == plan["reader_timestamps"]
    assert clip.numbers == plan["reader_frame_numbers"]
    assert list(tmp_path.iterdir()) == [tmp_path / "video.mp4"]


def test_identity_rejects_plan_tampering_and_changed_media(tmp_path):
    entry = plan_episode_acquisition(episode(tmp_path))
    changed = copy.deepcopy(entry)
    changed["plan"]["reader_indices"] = [1]
    with pytest.raises(ValueError, match="entry changed"):
        validate_acquisition_entry(changed)
    path = tmp_path / "video.mp4"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="source media changed"):
        validate_acquisition_entry(entry)


def test_original_media_required_and_question_deadline_enforced(tmp_path):
    with pytest.raises(ValueError, match="original_source_media_required"):
        plan_episode_acquisition(dict(frames=[1, 2]))
    original = episode(tmp_path)
    original["records"][0]["query_time_sec"] = 1
    with pytest.raises(ValueError, match="question deadline"):
        plan_episode_acquisition(original)


def test_manifest_split_aliases_share_their_entries(tmp_path):
    manifest = dict(
        schema=MANIFEST_SCHEMA,
        complete=True,
        config={},
        splits=dict(fit=[], dev=[]),
        fit=[],
        dev=[],
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    loaded = load_acquisition_manifest(path)
    assert all(loaded[name] is entries for name, entries in loaded["splits"].items())


def test_manifest_fit_shares_no_parent_with_an_evaluation_split(tmp_path):
    def manifest(**splits):
        path = tmp_path / "manifest.json"
        rows = {
            name: [dict(parent=parent) for parent in parents] for name, parents in splits.items()
        }
        path.write_text(json.dumps(dict(splits=rows)))
        return path

    load_acquisition_manifest(manifest(fit=["a", "b"], reader_fit_dev=["c"], test=["c"]))
    with pytest.raises(ValueError, match="FIT shares parent videos"):
        load_acquisition_manifest(manifest(fit=["a", "b"], reader_fit_dev=["b"]))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(observation_dt=0),
        dict(observation_dt=float("nan")),
        dict(reader_stride=True),
        dict(max_observations=1),
        dict(max_frame_age=-1),
    ],
)
def test_invalid_temporal_config_rejected(kwargs):
    with pytest.raises(ValueError):
        AcquisitionConfig(**kwargs)


def test_decimal_clock_boundary_does_not_select_the_preceding_illegal_frame():
    plan = make_acquisition_plan(clock(), reference(start=1.77))
    assert 6 * 0.3 < 1.8  # float tick arithmetic would request just before 1.8
    assert plan["requested_times"][0] == 1.8
    assert plan["selected"][0]["pts"] == 1.8
    assert plan["selected"][0]["frame_index"] == 54
    assert plan["temporal_protocol"] == TEMPORAL_PROTOCOL


def test_nextafter_future_frame_is_never_accepted_using_tolerance():
    source = clock()
    source["pts"][54] = math.nextafter(1.8, math.inf)
    full = make_acquisition_plan(source, reference())
    index = full["requested_times"].index(1.8)
    assert full["selected"][index]["frame_index"] == 53
    partial = make_acquisition_plan(source, reference(start=1.77))
    assert partial["requested_times"][0] == 2.1
    assert all(row["pts"] <= row["requested"][0] for row in partial["selected"])


def test_upper_boundary_does_not_append_a_nonclock_or_future_request():
    source = clock()
    source["pts"][54] = math.nextafter(1.8, -math.inf)
    ref = dict(
        legal_start_sec=0.0,
        legal_end_sec=1.81,
        query_time_sec=source["pts"][54],
        frame_stop_exclusive=55,
    )
    plan = make_acquisition_plan(source, ref)
    assert plan["requested_times"][-1] == 1.5
    assert all(value <= source["pts"][54] for value in plan["requested_times"])


def test_legacy_clock_entries_load_their_saved_frames_without_replanning(tmp_path):
    new = plan_episode_acquisition(episode(tmp_path))
    legacy = copy.deepcopy(new)
    plan = legacy["plan"]
    plan["temporal_protocol"] = LEGACY_TEMPORAL_PROTOCOL
    requests = [tick * 0.3 for tick in plan["observation_ticks"]]
    plan["requested_times"] = requests
    plan["selected"] = select_frames(clock()["pts"], requests, reference()["query_time_sec"])
    legacy["entry_sha256"] = contract_hash(
        {key: value for key, value in legacy.items() if key != "entry_sha256"}
    )
    old_clip = load_acquisition_entry(legacy)
    new_clip = load_acquisition_entry(new)
    assert old_clip.numbers[6] == 53
    assert new_clip.numbers[6] == 54
    invalid = copy.deepcopy(legacy)
    invalid["plan"]["temporal_protocol"] = "future_unknown_version"
    invalid["entry_sha256"] = contract_hash(
        {key: value for key, value in invalid.items() if key != "entry_sha256"}
    )
    with pytest.raises(ValueError, match="unknown acquisition temporal protocol"):
        validate_acquisition_entry(invalid)


def source_manifest(tmp_path, *, shared=False):
    """A one-entry manifest on the reader clock (every fourth observation) or the shared one."""
    config = (
        AcquisitionConfig() if shared else AcquisitionConfig(reader_stride=4, max_reader_frames=64)
    )
    entry = plan_episode_acquisition(episode(tmp_path), config)
    splits = dict(fit=[entry], dev=[])
    manifest = dict(
        schema=MANIFEST_SCHEMA,
        complete=True,
        config=entry["plan"]["config"],
        splits=splits,
        **splits,
    )
    return manifest


@pytest.mark.parametrize("damage", ["flag", "tick", "subset", "future", "requested"])
def test_clock_report_rejects_invalid_or_truncated_saved_plan(tmp_path, damage):
    source = source_manifest(tmp_path)
    plan = source["fit"][0]["plan"]
    if damage == "flag":
        plan["truncated"] = True
    elif damage == "tick":
        plan["observation_ticks"][4] += 1
    elif damage == "subset":
        plan["reader_indices"] = [0, 4]
    elif damage == "requested":
        plan["requested_times"][3] += 0.01
    else:
        plan["selected"][3]["pts"] = plan["requested_times"][3] + 0.001
    with pytest.raises(ValueError):
        clock_contract(source)


def test_the_two_clocks_report_their_intervals_and_decisions(tmp_path):
    (tmp_path / "reader").mkdir()
    (tmp_path / "shared").mkdir()
    reader = source_manifest(tmp_path / "reader")
    assert clock_contract(reader)["nominal_dt"] == 1.2
    with pytest.raises(ValueError, match="retimed"):
        clock_contract(reader, expected="observation")
    shared = source_manifest(tmp_path / "shared", shared=True)
    report = clock_contract(shared, expected="observation")
    assert report["nominal_dt"] == 0.3 and report["actual_dt"]["median"] == pytest.approx(0.3)
    assert report["splits"]["fit"] == dict(entries=1, frames=10, max_frames=10, decisions=9)
    assert not report["truncated"]
    fast = load_acquisition_entry(shared["fit"][0])
    plan = reader["fit"][0]["plan"]
    assert fast.stamps == [row["pts"] for row in plan["selected"]]
    assert fast.numbers == [row["frame_index"] for row in plan["selected"]]
    strided = load_acquisition_entry(reader["fit"][0])
    assert len(strided.frames) == 3
    assert all(
        torch.equal(fast.frames[i], frame)
        for i, frame in zip(plan["reader_indices"], strided.frames, strict=True)
    )


def test_new_plan_defaults_to_shared_observations(tmp_path):
    entry = plan_episode_acquisition(episode(tmp_path))
    plan = entry["plan"]
    assert plan["config"]["reader_stride"] == 1
    assert plan["config"]["max_reader_frames"] == 256
    assert plan["reader_indices"] == list(range(plan["acquisition_frames"]))
    assert len(load_acquisition_entry(entry).frames) == 10


def test_resolve_media_priority_and_absolute_passthrough(tmp_path, monkeypatch):
    monkeypatch.delenv("OCULA_MEDIA_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    abs_path = str(tmp_path / "abs.mp4")
    assert resolve_media({"video_path": abs_path}, media_root=tmp_path / "ignored") == {
        "video_path": abs_path
    }
    rel = "nextqa/NExTVideo/0000/1234.mp4"
    # Default fallback when missing from CWD: data/media/<rel>.
    assert resolve_media({"video_path": rel}) == {"video_path": f"data/media/{rel}"}
    # CWD relative file takes precedence over data/media when no root/env is set.
    cwd_file = tmp_path / rel
    cwd_file.parent.mkdir(parents=True)
    cwd_file.write_bytes(b"cwd")
    assert resolve_media({"video_path": rel}) == {"video_path": rel}
    # OCULA_MEDIA_ROOT overrides CWD; explicit media_root overrides OCULA_MEDIA_ROOT.
    env_root = tmp_path / "env_root"
    explicit_root = tmp_path / "explicit_root"
    monkeypatch.setenv("OCULA_MEDIA_ROOT", str(env_root))
    assert resolve_media({"video_path": rel}) == {"video_path": str(env_root / rel)}
    assert resolve_media({"video_path": rel}, media_root=explicit_root) == {
        "video_path": str(explicit_root / rel)
    }
    # TAR media_container also resolves relative paths cleanly.
    assert resolve_media({"media_container": "shards/s0.tar", "media_offset": 0}, explicit_root)[
        "media_container"
    ] == str(explicit_root / "shards/s0.tar")


def test_portable_media_contract_validates_and_decodes_without_mtime(tmp_path, monkeypatch):
    monkeypatch.delenv("OCULA_MEDIA_ROOT", raising=False)
    media_root = tmp_path / "media_root"
    rel = "perception_test/videos/video_0001.mp4"
    video_file = media_root / rel
    video_file.parent.mkdir(parents=True)
    write_video(video_file, 90)
    raw_entry = plan_episode_acquisition(
        dict(
            source="perception_test",
            video_id="video_0001",
            parent="perception_test:video_0001",
            media=dict(video_path=str(video_file)),
            media_identity=media_identity(dict(video_path=str(video_file))),
            plan=reference(),
            records=[],
        ),
        allow_unlabeled=True,
    )
    portable = copy.deepcopy(raw_entry)
    portable["source_contract"]["media"] = dict(video_path=rel)
    portable["source_contract"]["media_identity"] = dict(path=rel, bytes=video_file.stat().st_size)
    portable["source_contract_sha256"] = contract_hash(portable["source_contract"])
    portable["entry_sha256"] = contract_hash(
        {k: v for k, v in portable.items() if k != "entry_sha256"}
    )

    validate_acquisition_entry(portable, media_root=media_root)
    clip = load_acquisition_entry(portable, media_root=media_root)
    window = load_acquisition_window(portable, 2, 4, media_root=media_root)
    assert len(clip.frames) == 10 and len(window.frames) == 4
    assert torch.equal(clip.frames[2], window.frames[0])

    # Also resolves via OCULA_MEDIA_ROOT environment variable.
    monkeypatch.setenv("OCULA_MEDIA_ROOT", str(media_root))
    validate_acquisition_entry(portable)
    assert len(load_acquisition_window(portable, 0, 2).frames) == 2

    # Byte-size mismatch fails loudly.
    video_file.write_bytes(video_file.read_bytes() + b"x")
    with pytest.raises(ValueError, match="source media changed"):
        validate_acquisition_entry(portable, media_root=media_root)
    with pytest.raises(ValueError, match="source media changed"):
        load_acquisition_entry(portable, media_root=media_root)
    with pytest.raises(ValueError, match="source media changed"):
        load_acquisition_window(portable, 0, 2, media_root=media_root)

    # Path mismatch between media and media_identity fails loudly.
    bad_path = copy.deepcopy(portable)
    bad_path["source_contract"]["media_identity"]["path"] = "other/video.mp4"
    bad_path["source_contract_sha256"] = contract_hash(bad_path["source_contract"])
    bad_path["entry_sha256"] = contract_hash(
        {k: v for k, v in bad_path.items() if k != "entry_sha256"}
    )
    with pytest.raises(ValueError, match="source media path differs"):
        validate_acquisition_entry(bad_path, media_root=media_root)
