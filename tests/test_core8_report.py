"""Core8 reports are audited before the paired bootstrap compares two arms; diff pairs reports by
file name."""

import json

import numpy as np
import pytest
import yaml

from ocula.utils import file_hash
from scripts.tools import core8_report

VIDEOS = {"toy": {"v1": 2, "v2": 1}, "hrvideobench": {"h1": 1, "h2": 1}}


def write_suite(root):
    (root / "manifests").mkdir()
    datasets = {}
    for name, videos in VIDEOS.items():
        rows = [
            dict(
                bench=name,
                video_id=video,
                media=f"/media/{video}.mp4",
                records=[
                    dict(question_uid=f"{name}:{video}:{i}", options=["A. x", "B. y"], answer="A")
                    for i in range(count)
                ],
            )
            for video, count in videos.items()
        ]
        path = root / "manifests" / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        datasets[name] = dict(manifest=path.name, questions=sum(videos.values()))
    suite = root / "core8.yaml"
    suite.write_text(
        yaml.safe_dump(
            dict(
                manifests=str(root / "manifests"),
                datasets=datasets,
                statistics=dict(resamples=200, seed=47),
            )
        )
    )
    return suite


def write_report(root, arm, wrong=()):
    """Complete reports that answer A, the gold, except for the questions in `wrong`."""
    for name, videos in VIDEOS.items():
        manifest = root / "manifests" / f"{name}.jsonl"
        scores = []
        for video, count in videos.items():
            for i in range(count):
                uid = f"{name}:{video}:{i}"
                right = uid not in wrong
                scores.append(
                    dict(
                        uid=uid,
                        video=video,
                        option_logp_exact=dict(A=-0.1, B=-2.5) if right else dict(A=-2.5, B=-0.1),
                        prediction="A" if right else "B",
                        correct=float(right),
                    )
                )
        report = dict(
            read="pair:0.3s@256:16384",
            complete=True,
            failures=[],
            manifest_sha256=file_hash(manifest),
            scores=scores,
            summary={},
        )
        path = root / arm / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(report))
    return f"{arm}={root / arm}/{{dataset}}.json"


def collect(root, suite, *arms, host="host_a"):
    out = root / f"{host}.json"
    arguments = [f"--arm={arm}" for arm in arms]
    core8_report.main(["collect", f"--suite={suite}", f"--host={host}", *arguments, f"--out={out}"])
    return out


def compare(capsys, *arguments):
    capsys.readouterr()
    core8_report.main(["compare", *map(str, arguments)])
    return json.loads(capsys.readouterr().out)


def test_collect_and_compare(tmp_path, capsys):
    suite = write_suite(tmp_path)
    bits = collect(
        tmp_path, suite, write_report(tmp_path, "x"), write_report(tmp_path, "y", {"toy:v1:0"})
    )
    toy = json.loads(bits.read_text())["datasets"]["toy"]
    assert toy["uids"] == ["toy:v1:0", "toy:v1:1", "toy:v2:0"]
    assert toy["videos"] == ["v1", "v1", "v2"]
    assert toy["bits"] == dict(x="111", y="011")
    assert "scores" not in toy["headers"]["x"] and toy["headers"]["x"]["read"]
    result = compare(capsys, bits, "--arms", "x", "y", f"--suite={suite}")
    assert result["per_dataset"]["toy"]["delta_pp"] == pytest.approx(100 / 3)
    assert result["per_dataset"]["hrvideobench"]["ci95_pp"] == [0.0, 0.0]
    assert result["macro_delta_pp"] == pytest.approx(50 / 3)
    assert result["pooled_delta_pp"] == pytest.approx(20)
    assert result["macro_nohr_delta_pp"] == pytest.approx(100 / 3)
    assert result["pooled_accuracy_pp"] == [100, 80]
    low, high = result["macro_ci95_pp"]
    assert 0 <= low <= result["macro_delta_pp"] <= high


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r.update(complete=False), "incomplete"),
        (lambda r: r.update(manifest_sha256="0" * 64), "another manifest"),
        (lambda r: r["scores"].pop(), "questions differ"),
        (lambda r: r["scores"].append(r["scores"][0]), "questions differ"),
        (lambda r: r["scores"][0].update(prediction="B", correct=0.0), "recomputed"),
        (lambda r: r["scores"][0].update(correct=0.0), "recomputed"),
        (lambda r: r["scores"][0].update(correct="false"), "recomputed"),
        (lambda r: r["scores"][0].update(bench="different"), "benchmark"),
        (lambda r: r.update(complete="false"), "incomplete"),
    ],
    ids=[
        "incomplete",
        "manifest",
        "missing",
        "duplicate",
        "prediction",
        "correct",
        "truthy",
        "bench",
        "complete-string",
    ],
)
def test_collect_rejects_reports_that_fail_the_audit(tmp_path, change, message):
    suite = write_suite(tmp_path)
    arm = write_report(tmp_path, "x")
    path = tmp_path / "x/toy.json"
    report = json.loads(path.read_text())
    change(report)
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=message):
        collect(tmp_path, suite, arm)


def test_compare_refuses_arms_from_different_hosts(tmp_path, capsys):
    suite = write_suite(tmp_path)
    first = collect(tmp_path, suite, write_report(tmp_path, "x"), host="host_b")
    second = collect(tmp_path, suite, write_report(tmp_path, "y", {"toy:v2:0"}), host="host_a")
    with pytest.raises(ValueError, match="allow-cross-host"):
        compare(capsys, first, second, "--arms", "x", "y", f"--suite={suite}")
    result = compare(
        capsys, first, second, "--arms", "x", "y", f"--suite={suite}", "--allow-cross-host"
    )
    assert result["hosts"] == ["host_b", "host_a"]


def write_run(root, change=None):
    """One report per read; `change(read, report)` edits a report before it is written."""
    root.mkdir()
    for read in ("uniform", "ocula"):
        scores = [
            dict(
                uid=f"q{i}",
                bench="toy",
                video=f"v{i // 2}",
                prediction="A",
                option_logp_exact=dict(A=-0.1, B=-2.5),
                sampling=dict(selected_indices=[0, 9, 18 + i // 2]),
            )
            for i in range(4)
        ]
        report = dict(read=read, scores=scores)
        if change:
            change(read, report)
        (root / f"{read}.json").write_text(json.dumps(report))
    return root


def test_diff_accepts_equal_runs(tmp_path, capsys):
    core8_report.main(["diff", str(write_run(tmp_path / "a")), str(write_run(tmp_path / "b"))])
    assert capsys.readouterr().out.count("SAME (4 questions") == 2


def test_diff_compares_an_older_report_without_its_retired_sampling_metadata(tmp_path, capsys):
    def cut(stop, **retired):
        def edit(read, report):
            for row in report["scores"]:
                row["sampling"]["frame_cut"] = dict(stop_exclusive=stop, **retired)
                if retired:
                    row["sampling"]["declared_window_convention"] = "start_inclusive_end_exclusive"

        return edit

    retired = dict(
        source_sha256="a" * 64,
        source_size_bytes=7,
        content_sha256_verified=True,
        decoded_prefix_sha256="b" * 64,
    )
    tag = write_run(tmp_path / "tag", cut(40, **retired))
    core8_report.main(["diff", str(tag), str(write_run(tmp_path / "main", cut(40)))])
    assert capsys.readouterr().out.count("SAME (4 questions") == 2
    with pytest.raises(SystemExit, match="2 of 2 reports differ"):
        core8_report.main(["diff", str(tag), str(write_run(tmp_path / "other", cut(41)))])


def test_diff_accepts_logp_within_atol(tmp_path, capsys):
    def nudge(read, report):
        if read == "uniform":
            report["scores"][1]["option_logp_exact"]["B"] += 1e-9

    a, b = write_run(tmp_path / "a"), write_run(tmp_path / "b", nudge)
    with pytest.raises(SystemExit, match="1 of 2 reports differ"):
        core8_report.main(["diff", str(a), str(b)])
    core8_report.main(["diff", str(a), str(b), "--atol", "1e-6"])


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r["scores"].pop(), "1 questions in one report only"),
        (lambda r: r["scores"][2].update(prediction="B"), "1 predictions differ"),
        (lambda r: r["scores"][3]["sampling"].update(selected_indices=[0]), "1 videos sampled"),
        (lambda r: r["scores"][0]["option_logp_exact"].pop("B"), "max |d logp| inf"),
    ],
    ids=["question", "prediction", "sampling", "options"],
)
def test_diff_names_every_difference(tmp_path, capsys, change, message):
    def edit(read, report):
        if read == "ocula":
            change(report)

    a, b = write_run(tmp_path / "a"), write_run(tmp_path / "b", edit)
    with pytest.raises(SystemExit, match="1 of 2 reports differ"):
        core8_report.main(["diff", str(a), str(b)])
    out = capsys.readouterr().out
    assert "uniform.json: SAME" in out and "ocula.json: DIFF" in out and message in out


def test_diff_pairs_reports_by_file_name(tmp_path, capsys):
    a, b = write_run(tmp_path / "a"), write_run(tmp_path / "b")
    (b / "ocula.json").rename(b / "ocula.incomplete.json")
    with pytest.raises(SystemExit, match="2 of 3 reports differ"):
        core8_report.main(["diff", str(a), str(b)])
    out = capsys.readouterr().out
    assert "ocula.json: DIFF (only in A)" in out
    assert "ocula.incomplete.json: DIFF (only in B)" in out


def test_collect_parent_fallback_and_manifest_checks(tmp_path):
    (tmp_path / "manifests").mkdir()
    rows = [
        dict(
            bench="demo",
            video_id="v_missing",
            media="/a/1.mp4",
            records=[dict(question_uid="q0", options=["A. x", "B. y"], answer="A")],
        ),
        dict(
            bench="demo",
            video_id="v_null",
            parent=None,
            media="/a/2.mp4",
            records=[dict(question_uid="q1", options=["A. x", "B. y"], answer="A")],
        ),
        dict(
            bench="demo",
            video_id="v_blank",
            parent="   ",
            media="/a/3.mp4",
            records=[dict(question_uid="q2", options=["A. x", "B. y"], answer="A")],
        ),
        dict(
            bench="demo",
            video_id="v_explicit",
            parent="src_parent",
            media="/a/4.mp4",
            records=[dict(question_uid="q3", options=["A. x", "B. y"], answer="A")],
        ),
    ]
    manifest = tmp_path / "manifests/demo.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    suite = tmp_path / "core8.yaml"
    suite.write_text(
        yaml.safe_dump(
            dict(
                manifests=str(tmp_path / "manifests"),
                datasets=dict(demo=dict(manifest=manifest.name, questions=4)),
                statistics=dict(resamples=100, seed=47),
            )
        )
    )
    scores = [
        dict(
            uid=f"q{i}",
            video=row["video_id"],
            option_logp_exact=dict(A=-0.1, B=-2.0),
            prediction="A",
            correct=1.0,
            rotation=0,
            option_labels=["A", "B"],
            options_sha256=core8_report.options_sha256(["A. x", "B. y"]),
        )
        for i, row in enumerate(rows)
    ]
    report = dict(
        read="pair:0.3s@256:16384",
        complete=True,
        failures=[],
        manifest_sha256=file_hash(manifest),
        scores=scores,
        summary={},
    )
    (tmp_path / "arm").mkdir()
    (tmp_path / "arm/demo.json").write_text(json.dumps(report))
    bits_path = collect(tmp_path, suite, f"arm={tmp_path / 'arm'}/{{dataset}}.json")
    demo = json.loads(bits_path.read_text())["datasets"]["demo"]
    assert demo["parents"] == ["demo:v_missing", "demo:v_null", "demo:v_blank", "src_parent"]
    assert len(demo["manifest_content_sha256"]) == 64

    # Duplicate UID in manifest must fail collect.
    dup = tmp_path / "manifests/dup.jsonl"
    dup.write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="duplicate question UID"):
        core8_report.gold(dup)

    # Audit rejects video mismatch, nonzero rotation, option label mismatch, and bad options_sha256.
    for edit, match in (
        (lambda r: r["scores"][0].update(video="wrong"), "video differs"),
        (lambda r: r["scores"][0].update(rotation=1), "nonzero option rotation"),
        (lambda r: r["scores"][0].update(option_labels=["B", "A"]), "option labels"),
        (lambda r: r["scores"][0].update(options_sha256="0" * 64), "options_sha256"),
    ):
        bad = json.loads(json.dumps(report))
        edit(bad)
        bad_path = tmp_path / "arm/bad.json"
        bad_path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=match):
            core8_report.audit(bad_path, core8_report.gold(manifest), file_hash(manifest))


def test_paper_main_parent_vs_video_clustering_and_expanded_draws(tmp_path, capsys):
    """8 questions / 5 clips / 3 parents: parent-cluster CI differs from clip-cluster CI and matches
    explicit per-question expansion of the 4,000 draws to < 1e-14."""
    (tmp_path / "manifests").mkdir()
    # Parent p0 has 2 clips (c0: 2q, c1: 1q), p1 has 2 clips (c2: 2q, c3: 1q), p2 has 1 clip (c4: 2q).
    spec_rows = [
        ("c0", "p0", ["q0", "q1"]),
        ("c1", "p0", ["q2"]),
        ("c2", "p1", ["q3", "q4"]),
        ("c3", "p1", ["q5"]),
        ("c4", "p2", ["q6", "q7"]),
    ]
    manifest = tmp_path / "manifests/bench.jsonl"
    manifest.write_text(
        "".join(
            json.dumps(
                dict(
                    bench="bench",
                    video_id=clip,
                    parent=parent,
                    media=f"/m/{clip}.mp4",
                    records=[
                        dict(question_uid=uid, options=["A. x", "B. y"], answer="A") for uid in uids
                    ],
                )
            )
            + "\n"
            for clip, parent, uids in spec_rows
        )
    )
    suite = tmp_path / "core8.yaml"
    suite.write_text(
        yaml.safe_dump(
            dict(
                manifests=str(tmp_path / "manifests"),
                datasets=dict(bench=dict(manifest=manifest.name, questions=8)),
                statistics=dict(resamples=4000, seed=47),
            )
        )
    )

    def make_arm(name, correct_uids, reverse=False):
        scores = []
        for clip, parent, uids in spec_rows:
            for uid in uids:
                right = uid in correct_uids
                scores.append(
                    dict(
                        uid=uid,
                        video=clip,
                        parent=parent,
                        option_logp_exact=dict(A=-0.1, B=-2.0) if right else dict(A=-2.0, B=-0.1),
                        prediction="A" if right else "B",
                        correct=float(right),
                    )
                )
        if reverse:
            scores.reverse()
        path = tmp_path / name / "bench.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps(
                dict(
                    read="r",
                    complete=True,
                    failures=[],
                    manifest_sha256=file_hash(manifest),
                    scores=scores,
                    summary={},
                )
            )
        )
        return f"{name}={tmp_path / name}/{{dataset}}.json"

    # A wins on p0 (c0: q0,q1; c1: q2), loses on p2 (c4: q6,q7); net +1/8 = +12.5 pp.
    a_right = {"q0", "q1", "q2", "q3"}
    b_right = {"q3", "q6", "q7"}
    bits = collect(tmp_path, suite, make_arm("a", a_right), make_arm("b", b_right, reverse=True))
    paper = compare(capsys, bits, "--arms", "a", "b", f"--suite={suite}", "--preset", "paper-main")
    by_video = compare(
        capsys,
        bits,
        "--arms",
        "a",
        "b",
        f"--suite={suite}",
        "--preset",
        "suite",
        "--cluster",
        "video",
    )
    for override in (["--cluster", "video"], ["--resamples", "12"]):
        with pytest.raises(ValueError, match="paper-main"):
            compare(capsys, bits, "--arms", "a", "b", "--preset", "paper-main", *override)
    assert paper["preset"] == "paper-main" and paper["cluster"] == "parent"
    assert paper["resamples"] == 4000 and paper["seed"] == 47
    assert paper["per_dataset"]["bench"]["delta_pp"] == pytest.approx(12.5)
    assert paper["per_dataset"]["bench"]["clusters"] == 3
    assert by_video["per_dataset"]["bench"]["delta_pp"] == pytest.approx(12.5)
    assert paper["per_dataset"]["bench"]["ci95_pp"] != by_video["per_dataset"]["bench"]["ci95_pp"]
    # Independent per-question expansion of the 4,000 draws over the 3 sorted parents.
    rng = np.random.default_rng(47)
    by_p = {"p0": [1, 1, 1], "p1": [0, 0, 0], "p2": [-1, -1]}
    keys = sorted(by_p)
    expanded = []
    for _ in range(4000):
        draw = rng.integers(0, len(keys), size=len(keys))
        diffs = [d for idx in draw for d in by_p[keys[idx]]]
        expanded.append(100.0 * sum(diffs) / len(diffs))
    expected_ci = np.percentile(expanded, [2.5, 97.5]).tolist()
    assert np.allclose(paper["per_dataset"]["bench"]["ci95_pp"], expected_ci, atol=1e-14, rtol=0)


def test_compare_rejects_misaligned_arms_option_permutation_and_legacy_bits(tmp_path, capsys):
    suite = write_suite(tmp_path)
    bits_a = tmp_path / "arm_x.json"
    bits_b = tmp_path / "arm_y.json"
    core8_report.main(
        [
            "collect",
            f"--suite={suite}",
            "--host=host_a",
            f"--arm={write_report(tmp_path, 'x')}",
            f"--out={bits_a}",
        ]
    )
    core8_report.main(
        [
            "collect",
            f"--suite={suite}",
            "--host=host_a",
            f"--arm={write_report(tmp_path, 'y')}",
            f"--out={bits_b}",
        ]
    )

    # Misaligned UID order between two bits files is rejected.
    misaligned = tmp_path / "misaligned.json"
    data = json.loads(bits_b.read_text())
    toy = data["datasets"]["toy"]
    toy["uids"] = list(reversed(toy["uids"]))
    toy["videos"] = list(reversed(toy["videos"]))
    toy["parents"] = list(reversed(toy["parents"]))
    toy["bits"]["y"] = toy["bits"]["y"][::-1]
    misaligned.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different questions"):
        compare(
            capsys,
            bits_a,
            misaligned,
            "--arms",
            "x",
            "y",
            f"--suite={suite}",
            "--preset",
            "paper-main",
        )

    # Same logical manifest on another media root keeps identical manifest_content_sha256.
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    relocated_suite = write_suite(relocated)
    for manifest in (relocated / "manifests").glob("*.jsonl"):
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        for row in rows:
            row["media"] = "/another_disk" + row["media"]
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    bits_rel = collect(relocated, relocated_suite, write_report(relocated, "w"), host="host_a")
    same_logic = compare(
        capsys, bits_a, bits_rel, "--arms", "x", "w", f"--suite={suite}", "--preset", "paper-main"
    )
    assert same_logic["macro_delta_pp"] == 0.0 and same_logic["macro_significant_95"] is False

    # Permuting option order changes manifest_content_sha256 and is rejected even if bits match.
    alt_root = tmp_path / "alt"
    alt_root.mkdir()
    alt_suite = write_suite(alt_root)
    toy_manifest = alt_root / "manifests/toy.jsonl"
    rows = [json.loads(line) for line in toy_manifest.read_text().splitlines()]
    for row in rows:
        for rec in row["records"]:
            rec["options"] = ["A. y", "B. x"]
            rec["answer"] = "B"
    toy_manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for name, videos in VIDEOS.items():
        manifest = alt_root / "manifests" / f"{name}.jsonl"
        scores = []
        for video, count in videos.items():
            for i in range(count):
                uid = f"{name}:{video}:{i}"
                is_toy = name == "toy"
                scores.append(
                    dict(
                        uid=uid,
                        video=video,
                        option_logp_exact=dict(A=-2.5, B=-0.1) if is_toy else dict(A=-0.1, B=-2.5),
                        prediction="B" if is_toy else "A",
                        correct=1.0,
                    )
                )
        (alt_root / "z").mkdir(exist_ok=True)
        (alt_root / "z" / f"{name}.json").write_text(
            json.dumps(
                dict(
                    read="r",
                    complete=True,
                    failures=[],
                    manifest_sha256=file_hash(manifest),
                    scores=scores,
                    summary={},
                )
            )
        )
    bits_z = collect(alt_root, alt_suite, f"z={alt_root / 'z'}/{{dataset}}.json", host="host_a")
    with pytest.raises(ValueError, match="option order differs"):
        compare(
            capsys, bits_a, bits_z, "--arms", "x", "z", f"--suite={suite}", "--preset", "paper-main"
        )

    # Legacy bits without parents / manifest_content_sha256 still work on suite, fail on paper-main.
    legacy = tmp_path / "legacy.json"
    old = json.loads(bits_a.read_text())
    for ds in old["datasets"].values():
        ds.pop("parents")
        ds.pop("manifest_content_sha256")
        ds["bits"]["y"] = ds["bits"]["x"]
    legacy.write_text(json.dumps(old))
    out = compare(capsys, legacy, "--arms", "x", "y", f"--suite={suite}")
    assert out["macro_delta_pp"] == 0.0
    with pytest.raises(ValueError, match="re-run collect"):
        compare(capsys, legacy, "--arms", "x", "y", f"--suite={suite}", "--preset", "paper-main")


def test_significant_95_handles_zero_boundary_strictly():
    assert core8_report.significant_95([0.0, 0.0]) is False
    assert core8_report.significant_95([0.0, 12.5]) is False
    assert core8_report.significant_95([-12.5, 0.0]) is False
    assert core8_report.significant_95([-0.1, 0.1]) is False
    assert core8_report.significant_95([1e-9, 5.0]) is True
    assert core8_report.significant_95([-5.0, -1e-9]) is True
    # Zero-endpoint CI from paired_bootstrap (single winning cluster among two identical others).
    res = core8_report.paired_bootstrap(
        {"d": (["p0", "p1", "p2", "p3"], "1111", "0111")}, 4000, 47, include_significance=True
    )
    lo, hi = res["per_dataset"]["d"]["ci95_pp"]
    assert lo == 0.0 and hi > 0.0
    assert res["per_dataset"]["d"]["significant_95"] is False
    assert res["macro_significant_95"] is False


def test_paper_main_single_parent_and_digest_validation(tmp_path, capsys):
    suite = write_suite(tmp_path)
    bits = collect(
        tmp_path, suite, write_report(tmp_path, "a"), write_report(tmp_path, "b", {"toy:v1:0"})
    )
    data = json.loads(bits.read_text())
    for ds in data["datasets"].values():
        ds["parents"] = ["one"] * len(ds["uids"])
    bits.write_text(json.dumps(data))
    result = compare(capsys, bits, "--arms", "a", "b", "--preset", "paper-main")
    toy = result["per_dataset"]["toy"]
    assert toy["clusters"] == 1 and toy["questions"] == 3
    assert toy["ci95_pp"] == pytest.approx([100 / 3, 100 / 3])
    data["datasets"]["toy"]["manifest_content_sha256"] = "unverified"
    bits.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="manifest_content_sha256"):
        compare(capsys, bits, "--arms", "a", "b", "--preset", "paper-main")
