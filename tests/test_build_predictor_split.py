"""The Predictor split (scripts/data/build_predictor_split.py) drops Core8 aliases, keeps FIT and
DEV parent/media-disjoint and checks the candidates against the labels."""

import copy
import json

import pytest

from ocula.data.acquisition import (
    MANIFEST_SCHEMA,
    TEMPORAL_PROTOCOL,
    contract_hash,
    load_acquisition_manifest,
)
from ocula.data.eval_protocol import load_core8
from ocula.data.labels import GazeLabel
from ocula.data.semantic_gaze import SOURCE, TIMING, VERSION
from scripts.data import build_predictor_split as split
from tests.fakes import NUMBERS, POINTS, STAMPS

RECORDS = [  # source, name, parent, media
    ("nextqa", "n0", "core:shared", "n0"),  # parent of a Core8 video
    ("nextqa", "n1", "nextqa:n1", "n0"),  # shares media with n0
    ("nextqa", "n2", "nextqa:n2", "n2"),
    ("nextqa", "n3", "nextqa:n3", "n3"),
    ("perception_test", "p0", "pt:p0", "p0"),
    ("perception_test", "p1", "pt:pair", "p1"),
    ("perception_test", "p2", "pt:pair", "p2"),  # same parent as p1
    ("perception_test", "p3", "pt:p3", "p3"),
]


def release(root):
    clock = [dict(frame_index=n, pts=t) for n, t in zip(NUMBERS, STAMPS, strict=True)]
    config = dict(observation_dt=0.3)
    entries = [
        dict(
            video=[source, name],
            parent=parent,
            source=source,
            entry_sha256=name,
            source_contract=dict(media=dict(video_path=f"/media/{media}.mp4")),
            plan=dict(
                selected=clock,
                reader_indices=list(range(len(clock))),
                temporal_protocol=TEMPORAL_PROTOCOL,
                config=config,
            ),
        )
        for source, name, parent, media in RECORDS
    ]
    manifest = dict(
        schema=MANIFEST_SCHEMA, complete=True, config=config, splits=dict(fit=entries), fit=entries
    )
    decisions = sorted(POINTS, key=int)
    protocol = dict(
        version=VERSION,
        teacher_source=SOURCE,
        timing_contract=TIMING,
        sensor_independent=True,
        selected=[
            dict(
                video=e["video"],
                parent=e["parent"],
                entry_sha256=e["entry_sha256"],
                reader_frames=clock,
                decision_frames=decisions,
            )
            for e in entries
        ],
    )
    index = {str(n): i for i, n in enumerate(NUMBERS)}
    meta = {
        n: dict(
            target_time_seconds=STAMPS[index[n]],
            current_time_seconds=STAMPS[index[n] - 1],
            confidence=0.9,
        )
        for n in decisions
    }
    labels = [
        dict(
            video=e["video"],
            parent=e["parent"],
            source=SOURCE,
            entry_sha256=e["entry_sha256"],
            protocol_sha256=contract_hash(protocol),
            complete=True,
            history_policy="teacher",
            frames=POINTS,
            teacher_meta=meta,
            resolved_frames=decisions,
            masked_frames={},
        )
        for e in entries
    ]
    choices = {n: [[p["x"], p["y"], 2, 0], [0.9, 0.9, 1, 1]] for n, p in POINTS.items()}
    candidates = [dict(video=e["video"], frames=choices) for e in entries]
    core8 = root / "core8"
    core8.mkdir()
    datasets = list(load_core8()["datasets"])
    for name in datasets:
        (core8 / f"{name}.jsonl").write_text("")
    public = dict(parent="core:shared", media="/media/core.mp4", records=[dict(answer="A")])
    (core8 / f"{datasets[0]}.jsonl").write_text(json.dumps(public) + "\n")
    paths = dict(
        manifest=root / "manifest.json",
        labels=root / "labels.jsonl",
        candidates=root / "candidates.jsonl",
        label_protocol=root / "protocol.json",
    )
    paths["manifest"].write_text(json.dumps(manifest))
    paths["label_protocol"].write_text(json.dumps(protocol))
    paths["labels"].write_text("".join(json.dumps(row) + "\n" for row in labels))
    paths["candidates"].write_text("".join(json.dumps(row) + "\n" for row in candidates))
    arguments = [f"--{name.replace('_', '-')}={path}" for name, path in paths.items()]
    return [*arguments, f"--core8={core8}", "--sources", "nextqa", "perception_test"]


def videos(path):
    return {tuple(e["video"])[1] for e in load_acquisition_manifest(path)["fit"]}


def test_split_drops_core8_aliases_and_keeps_parent_groups_whole(tmp_path):
    arguments = release(tmp_path)
    out = tmp_path / "split"
    split.main([*arguments, "--dev-per-source=1", "--seed=3", f"--out={out}"])
    fit, dev = videos(out / "fit/manifest.json"), videos(out / "dev/manifest.json")
    assert not fit & dev
    assert fit | dev == {name for _, name, _, _ in RECORDS} - {"n0", "n1"}
    assert {"p1", "p2"} <= dev  # seed 3 draws the two-record group
    summary = json.loads((out / "summary.json").read_text())
    assert summary["core8_excluded_records"] == 2
    assert summary["splits"]["dev"]["parents_by_source"] == {"nextqa": 1, "perception_test": 1}
    rows = set((tmp_path / "labels.jsonl").read_text().splitlines())
    assert set((out / "fit/labels.jsonl").read_text().splitlines()) <= rows

    again = tmp_path / "again"
    split.main([*arguments, f"--dev-roster={out / 'dev_roster.json'}", f"--out={again}"])
    for name in (
        "fit/manifest.json",
        "fit/labels.jsonl",
        "dev/candidates.jsonl",
        "dev_roster.json",
    ):
        assert (again / name).read_bytes() == (out / name).read_bytes()


@pytest.mark.parametrize("roots", ["separate", "shared", "env"])
def test_split_resolves_symlinked_core8_media_and_writes_a_portable_roster(
    tmp_path, monkeypatch, roots
):
    args = release(tmp_path)
    train = tmp_path / "training mount"
    benchmark = tmp_path / "benchmark mount" if roots == "separate" else train
    train.mkdir()
    benchmark.mkdir(exist_ok=True)
    monkeypatch.setenv("OCULA_MEDIA_ROOT", str(train if roots == "env" else tmp_path / "unused"))
    flags = [] if roots == "env" else ["--media-root", str(train)]
    if roots == "separate":
        flags.extend(["--core8-media-root", str(benchmark)])

    shared = train / "perception_test/videos/video_10006.mp4"
    shared.parent.mkdir(parents=True)
    shared.touch()
    (benchmark / "benchmark.mp4").symlink_to(shared)
    (train / "other.mp4").symlink_to(shared)
    core = tmp_path / "core8" / f"{next(iter(load_core8()['datasets']))}.jsonl"
    core.write_text(json.dumps(dict(parent="different:parent", media="benchmark.mp4")) + "\n")
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for e in manifest["fit"]:
        name = e["video"][1]
        rel = {"n0": str(shared.relative_to(train)), "n1": "other.mp4"}.get(name, f"{name}.mp4")
        e["source_contract"]["media"]["video_path"] = rel
    manifest["splits"]["fit"] = manifest["fit"]
    manifest_path.write_text(json.dumps(manifest))
    out = tmp_path / "split"
    split.main([*args, *flags, "--dev-per-source=1", "--seed=3", f"--out={out}"])
    assert videos(out / "fit/manifest.json") | videos(out / "dev/manifest.json") == {
        "n2",
        "n3",
        "p0",
        "p1",
        "p2",
        "p3",
    }
    roster_path = out / "dev_roster.json"
    for row in json.loads(roster_path.read_text())["heldout_records"]:
        assert row["media"] == [f"{row['video'][1]}.mp4"]
    again = tmp_path / "restored"
    split.main([*args, *flags, f"--dev-roster={roster_path}", f"--out={again}"])
    assert videos(again / "dev/manifest.json") == videos(out / "dev/manifest.json")


def test_core8_tar_aliases_preserve_member_boundaries(tmp_path):
    train, core = tmp_path / "train", tmp_path / "bench"
    train.mkdir()
    core.mkdir()
    archive = train / "clips.tar"
    archive.touch()
    (core / "alias.tar").symlink_to(archive)

    def entry(parent, path, offset):
        media = dict(media_container=path, media_offset=offset, media_bytes=512)
        return dict(parent=parent, source_contract=dict(media=media))

    first = entry("a", "clips.tar", 512)
    second = entry("b", "clips.tar", 1536)
    path = tmp_path / "bench.jsonl"
    path.write_text(
        json.dumps(dict(parent="c", media=entry("c", "alias.tar", 512)["source_contract"]["media"]))
    )
    kept, _ = split.isolate([first, second], split.exclusion_entries(path), train, core)
    assert kept == [second]


def test_a_roster_must_hold_whole_groups(tmp_path):
    arguments = release(tmp_path)
    roster = [dict(video=["perception_test", "p1"], parent="pt:pair", media=["/media/p1.mp4"])]
    (tmp_path / "roster.json").write_text(json.dumps(dict(heldout_records=roster)))
    with pytest.raises(ValueError, match="roster does not match"):
        split.main([*arguments, f"--dev-roster={tmp_path / 'roster.json'}", "--out=out"])


def test_benchmark_exclusions_keep_only_parent_and_media(tmp_path):
    path = tmp_path / "benchmark.jsonl"
    path.write_text(
        json.dumps(dict(parent="public:1", media="/data/public.mp4", records=[dict(answer="A")]))
        + "\n"
    )
    assert split.exclusion_entries(path) == [
        dict(parent="public:1", source_contract=dict(media=dict(video_path="/data/public.mp4")))
    ]


def test_different_tar_members_are_not_aliases():
    first = dict(
        source_contract=dict(
            media=dict(media_container="/data/videos.tar", media_offset=1024, media_bytes=10)
        )
    )
    second = copy.deepcopy(first)
    second["source_contract"]["media"]["media_offset"] = 2048
    assert split.media_key(first) != split.media_key(second)
    assert split.media_key(first) == ("/data/videos.tar", 1024, 10)


def test_a_candidate_set_starts_at_the_decisions_label(tmp_path):
    path = tmp_path / "candidates.jsonl"
    video = ("source", "x")
    row = dict(video=video, frames={"2": [[0.2, 0.3, 5, 0], [0.8, 0.6, 4, 1]]})
    path.write_text(json.dumps(row) + "\n")
    labels = {video: {2: GazeLabel(0.2, 0.3)}}
    split.check_candidates(path, labels, [dict(video=video)])
    row["frames"]["2"][0][0] = 0.25
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="c1"):
        split.check_candidates(path, labels, [dict(video=video)])


def test_duplicate_and_missing_candidate_frames_are_rejected(tmp_path):
    path = tmp_path / "c.jsonl"
    v = ("s", "v")
    r = dict(video=v, frames={"2": [[0.2, 0.3, 5, 0]]})
    path.write_text((json.dumps(r) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate"):
        split.check_candidates(path, {v: {2: GazeLabel(0.2, 0.3)}}, [dict(video=v)])
    path.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="frame mismatch"):
        split.check_candidates(
            path, {v: {2: GazeLabel(0.2, 0.3), 4: GazeLabel(0.4, 0.5)}}, [dict(video=v)]
        )
