"""Label files: the format and the read encoding."""

import json

import pytest

from ocula.data.labels import GazeLabel, load_labels, write_labels


def test_labels_round_trip_with_g_as_the_gate(tmp_path):
    path = tmp_path / "labels.jsonl"
    write_labels(
        path,
        [
            dict(
                video=["perception_test", "video_1"],
                frames={
                    "12": dict(x=0.25, y=0.5, g=0.0),
                    "48": dict(g=1.0),
                    "84": dict(x=0.5, y=0.5),
                },
            )
        ],
    )
    labels = load_labels(path)[("perception_test", "video_1")]
    assert labels[12] == GazeLabel(0.25, 0.5, True)
    assert labels[48] == GazeLabel(None, None, False) and not labels[48].has_gaze
    assert labels[84].fovea is None and labels[84].has_gaze


@pytest.mark.parametrize("frame", [dict(x=1.5, y=0.5), dict(x=0.5), dict(g=0.5), dict(g=True), {}])
def test_invalid_frames_are_rejected(tmp_path, frame):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(dict(video=["s", "v"], frames={"0": frame})) + "\n")
    with pytest.raises(ValueError):
        load_labels(path)


def test_a_video_appears_once(tmp_path):
    path = tmp_path / "twice.jsonl"
    row = json.dumps(dict(video=["s", "v"], frames={"0": dict(g=1.0)}))
    path.write_text(row + "\n" + row + "\n")
    with pytest.raises(ValueError, match="twice"):
        load_labels(path)
