"""Control placements from a uniform-reset gaze export (scripts/data/control_placements.py)."""

import json

import pytest

from ocula.data.labels import load_labels
from scripts.data import control_placements
from scripts.data.control_placements import random_row, transform
from scripts.evaluate import Loop, loop_control_gaze


def test_centre_static_and_shuffled_placements_transform_the_export():
    def row(video, points):
        return dict(
            video=["b", video],
            frames={str(10 * k): dict(g=0.0, x=x, y=y) for k, (x, y) in enumerate(points)},
        )

    rows = [row("v1", [(0.1, 0.1), (0.2, 0.2)]), row("v2", [(0.9, 0.9), (0.8, 0.8), (0.7, 0.7)])]
    centre = transform(rows, "centre", 47)
    assert all(f == dict(g=0.0, x=0.5, y=0.5) for r in centre for f in r["frames"].values())
    static = transform(rows, "static", 47)
    assert static[0]["frames"]["0"]["x"] == pytest.approx((0.1 + 0.2 + 0.9 + 0.8 + 0.7) / 5)
    shuffle = {tuple(r["video"]): r for r in transform(rows, "shuffle", 47)}
    assert (
        shuffle[("b", "v1")]["donor"] == ["b", "v2"]
        and shuffle[("b", "v1")]["frames"]["10"]["x"] == 0.7
    )
    assert set(shuffle[("b", "v2")]["frames"]) == {"0", "10", "20"}
    (lone,) = transform([row("v1", [(0.1, 0.1)])], "shuffle", 47)
    assert lone["frames"] == {} and lone["donor"] is None


def exported(video, frames, chunk=4):
    starts = frames[::chunk]
    return dict(
        video=["bench", video],
        parent=f"bench:{video}",
        frames={str(n): dict(g=1.0) if n in starts else dict(g=0.0, x=0.5, y=0.25) for n in frames},
        uniform_episode_frames=starts,
        chunk=chunk,
        observation_unit="native_pair",
        complete=True,
        exact_shared_loop=True,
        encoder_calls=len(frames),
    )


def test_random_points_follow_the_seeded_control_and_keep_uniform_resets(tmp_path):
    rows = [exported("a", [3, 9, 15, 21, 27, 33]), exported("b", [0, 6, 12])]
    source = tmp_path / "export.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "random.jsonl"
    argv = ["--placements", str(source), "--mode", "random", "--out", str(out), "--seed", "47"]
    control_placements.main(argv)
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert set(load_labels(out)) == {("bench", "a"), ("bench", "b")}
    loop = Loop(None, 4, control="seededrandom", seed=47)
    first = written[0]
    assert first["frames"]["3"] == first["frames"]["27"] == dict(g=1.0)
    assert (first["frames"]["21"]["x"], first["frames"]["21"]["y"]) == loop_control_gaze(
        loop, ("bench", "a"), 3, 21
    )
    assert (first["frames"]["33"]["x"], first["frames"]["33"]["y"]) == loop_control_gaze(
        loop, ("bench", "a"), 27, 33
    )
    assert first["frames"]["9"] != written[1]["frames"]["6"]
    assert "encoder_calls" not in first and first["seed"] == 47
    assert first["uniform_episode_frames"] == [3, 27]


def test_centre_reset_exports_are_rejected():
    row = exported("a", [3, 9, 15])
    row.update(uniform_episode_frames=[], frames={"3": dict(g=0.0, x=0.5, y=0.5)})
    with pytest.raises(ValueError, match="uniform episode resets"):
        random_row(row, 47)


def test_shuffled_exports_keep_the_target_episode_resets():
    rows = [exported("short", list(range(3)), 2), exported("long", list(range(5)), 2)]
    rows[0]["frames"]["1"]["x"] = 0.1
    rows[1]["frames"]["1"]["x"] = 0.8
    rows[1]["frames"]["3"]["x"] = 0.7
    short, long = transform(rows, "shuffle", 47)
    for row in (short, long):
        assert [int(k) for k, v in row["frames"].items() if v["g"] == 1] == row[
            "uniform_episode_frames"
        ]
    assert short["frames"]["1"]["x"] == 0.8
    assert long["frames"]["1"]["x"] == long["frames"]["3"]["x"] == 0.1


def test_static_supports_an_all_reset_export_and_rejects_a_centre_reset_input():
    row = exported("only", [3])
    assert transform([row], "static", 47)[0]["frames"] == row["frames"]
    row.update(
        initial_read="centre_warp",
        uniform_episode_frames=[],
        frames={"3": dict(g=0.0, x=0.5, y=0.5)},
    )
    with pytest.raises(ValueError, match="uniform episode resets"):
        transform([row], "static", 47)


def test_shuffle_uses_only_donors_that_have_a_fixation():
    reset_only = exported("no_gaze", [0])
    first = exported("first", [0, 1, 2], chunk=2)
    second = exported("second", [0, 1])
    a, b, c = transform([reset_only, first, second], "shuffle", 47)
    assert a["donor"] is None and a["frames"] == reset_only["frames"]
    assert b["donor"] == second["video"] and c["donor"] == first["video"]
    _, lone = transform([reset_only, first], "shuffle", 47)
    assert lone["donor"] is None and lone["frames"] == {}
