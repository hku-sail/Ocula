"""Core8 manifest building (scripts/data/build_manifest.py): option lettering, a benchmark
loader, and source clips that keep their loader's recording identity for grouped statistics."""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scripts.data.build_manifest import (
    add,
    hrvideobench,
    lettered,
    perception_valid,
    record,
    tempcompass_mc,
    tomato,
    tomato_parent,
)


def test_lettered():
    assert lettered(["A. x", "B) y", "z"]) == ["A. x", "B. y", "C. z"]
    with pytest.raises(ValueError):
        lettered(["B. x", "A. y"])


def test_hrvideobench_builder(tmp_path):
    row = dict(
        video_path="videos/clip_1.mp4",
        qa=dict(question="Color?", answer="red"),
        mcq=dict(correct_option="C. red", options=["A. blue", "B. green", "C. red", "D. pink"]),
        category="object",
        qa_type="Object Property Recognition",
    )
    (tmp_path / "hrvideobench.jsonl").write_text(json.dumps(row) + "\n")
    (video,) = hrvideobench(tmp_path)
    (record,) = video["records"]
    assert video["video_id"] == "clip_1" and record["answer"] == "C"
    assert record["options"][2] == "C. red" and record["task_type"] == "mcq"


def test_tomato_clips_keep_their_source_recording(tmp_path):
    pd = pytest.importorskip("pandas")

    folder = tmp_path / "TOMATO/annotations/data"
    folder.mkdir(parents=True)
    pd.DataFrame(
        [
            dict(
                demonstration_type="human",
                key=key,
                question="Which object?",
                options=["Cup", "Pen"],
                answer=0,
                motion_type="detail",
            )
            for key in ("0209-01", "0209-02")
        ]
    ).to_parquet(folder / "test.parquet")
    rows = tomato(tmp_path)
    assert len(rows) == 2
    assert {row["parent"] for row in rows} == {"tomato:human/0209"}
    assert [row["records"][0]["question_uid"] for row in rows] == [
        "tomato:human/0209-01:0",
        "tomato:human/0209-02:1",
    ]
    assert rows[0]["records"][0]["options"] == ["A. Cup", "B. Pen"]
    assert rows[0]["records"][0]["meta"] == dict(category="detail")


def test_tomato_parent_uses_recording_urls_and_ignores_search_pages():
    direct = "https://example.org/source.mp4"
    rows = [
        {"key": "0217-00", "video_source_url": "https://www.youtube.com/watch?v=cyaRkOXDhOk"},
        {"key": "0182-02", "video_source_url": "https://www.youtube.com/watch?t=8&v=cyaRkOXDhOk"},
        {"key": "0344-01", "video_source_url": direct},
        {"key": "0801-05", "video_source_url": "https://www.youtube.com/results?search_query=x"},
    ]
    parents = [tomato_parent({**row, "demonstration_type": "object"}) for row in rows]
    assert parents == [
        "youtube:cyaRkOXDhOk",
        "youtube:cyaRkOXDhOk",
        "source_url_sha256:" + hashlib.sha256(direct.encode()).hexdigest(),
        "tomato:object/0801",
    ]


def test_add_rejects_conflicting_recording_id_for_one_clip():
    videos = {}
    question = record("q", "What?", ["Cup", "Pen"], "A")
    add(videos, "benchmark", "clip", Path("/clip.mp4"), question, parent="recording1")
    with pytest.raises(ValueError, match="conflicting source parents"):
        add(videos, "benchmark", "clip", Path("/clip.mp4"), question, parent="recording2")


def test_tempcompass_reverse_pair_shares_source_parent(tmp_path):
    pd = pytest.importorskip("pandas")

    folder = tmp_path / "multi-choice"
    folder.mkdir()
    pd.DataFrame(
        [
            dict(
                video_id=video_id,
                dim="direction",
                question="Which way?\nA. Left\nB. Right",
                answer=answer,
            )
            for video_id, answer in (("123", "A"), ("123_reverse", "B"))
        ]
    ).to_parquet(folder / "test-00000-of-00001.parquet")
    rows = tempcompass_mc(tmp_path)
    assert len(rows) == 2
    assert {row["parent"] for row in rows} == {"tempcompass:123"}
    assert [row["records"][0]["answer"] for row in rows] == ["A", "B"]


def test_perception_frame_cuts_match_the_official_mapping(tmp_path):
    valid = tmp_path / "valid"
    valid.mkdir()
    question = dict(
        id=0,
        question="Color?",
        options=["red", "blue"],
        answer_id=0,
        area="objects",
        reasoning="mc",
    )
    with zipfile.ZipFile(valid / "mc_question_valid_annotations.zip", "w") as archive:
        annotations = {key: {"mc_question": [question]} for key in ("clip1", "clip2")}
        archive.writestr("mc_question_valid.json", json.dumps(annotations))
    path = valid / "cut_frame_mapping_valid.json"
    mapping = b'{"clip1": 17, "clip2": -1}\n'
    path.write_bytes(mapping)
    rows = perception_valid(tmp_path)
    assert [r["frame_cut"] for r in rows] == [
        {
            "schema": "decoded_frame_cut_v1",
            "index_basis": "decoded_presentation_order_zero_based",
            "convention": "declared_protocol_stop_exclusive",
            "stop_exclusive": stop,
            "mapping_sha256": hashlib.sha256(mapping).hexdigest(),
            "video_id": video_id,
        }
        for video_id, stop in (("clip1", 17), ("clip2", -1))
    ]
    path.write_text('{"clip1": 17}')
    with pytest.raises(ValueError, match="missing Perception Test frame cut for clip2"):
        perception_valid(tmp_path)
    path.write_text('{"clip1": 17, "clip2": 0}')
    with pytest.raises(ValueError, match="stop_exclusive"):
        perception_valid(tmp_path)
