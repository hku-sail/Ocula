"""Strict manifest and offline report tests, without simulator or accelerator."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from integrations.robotwin import launcher
from integrations.robotwin.rollout import (
    DEFAULT_CONFIG,
    contract,
    journal,
    load_config,
    manifest,
    model_identity,
    rows,
    run_cell,
)
from ocula_vla.normalization import TASKS_50
from scripts.tools.robotwin_report import compare

CONFIG = dict(load_config(), robotwin_commit="a" * 40)
META = dict(model_id="A", action_norm_mode="q99")


def sample(i, task=TASKS_50[0], split="clean"):
    return dict(task=task, split=split, episode_id=i, seed=100 + i, instruction=f"lift {i}")


def result(row, success, model="A"):
    return dict(row, success=success, model_id=model, action_norm_mode="q99", **contract(CONFIG))


@pytest.fixture
def plan(tmp_path):
    path = tmp_path / "episode_manifest.jsonl"
    journal(path, [sample(i) for i in range(4)])
    return manifest(path, CONFIG, subset=True)


def test_manifest_rejects_unpaired_inputs(tmp_path):
    path = tmp_path / "episode_manifest.jsonl"
    with pytest.raises(FileNotFoundError):
        manifest(path, CONFIG)
    for wrong in (
        dict(sample(1), instruction=" "),
        dict(sample(1), seed=False),
        dict(sample(1), episode_id=1.0),
        {"task": TASKS_50[0], "split": "clean", "episode_id": 0, "seed": 1},
    ):
        journal(path, [wrong])
        with pytest.raises(ValueError):
            manifest(path, CONFIG, subset=True)
    for row in (sample(0), dict(sample(1), seed=100), dict(sample(1), episode_id=0)):
        journal(path, [sample(0), row])
        with pytest.raises(ValueError, match="duplicate"):
            manifest(path, CONFIG, subset=True)
    journal(path, [sample(0)])
    with pytest.raises(ValueError, match="10000"):
        manifest(path, CONFIG)
    bad = tmp_path / "config.yml"
    bad.write_text(DEFAULT_CONFIG.read_text().replace("topp", "invalid"))
    with pytest.raises(ValueError, match="control protocol"):
        load_config(bad)
    for key in ("source_hw", "gaze_update_actions", "execute_horizonn"):
        bad.write_text(DEFAULT_CONFIG.read_text() + f"\n{key}: 18\n")
        with pytest.raises(ValueError, match="expected only"):
            load_config(bad)


def test_resume_never_replaces_seed_or_model(plan, tmp_path):
    path = tmp_path / "episodes.jsonl"
    seen = []

    def run(row):
        seen.append(row["seed"])
        if row["seed"] == 101:
            raise RuntimeError("expert rejected seed")
        return True, 10

    with pytest.raises(RuntimeError, match="rejected"):
        run_cell(plan, path, CONFIG, META, run)
    assert seen == [100, 101]

    def replace_seed(row):
        row["seed"] += 1
        return True, 1

    with pytest.raises(ValueError, match="changed during execution"):
        run_cell(plan, path, CONFIG, META, replace_seed)
    first = list(rows(path))
    assert len(first) == 1
    for change in (
        dict(seed=777),
        dict(instruction="replacement"),
        dict(model_id="stale"),
        dict(action_norm_mode="min_max"),
        dict(control_protocol="wrong"),
        dict(window_mode="reset"),
    ):
        journal(path, [dict(first[0], **change)])
        with pytest.raises(ValueError):
            run_cell(plan, path, CONFIG, META, run)
    assert seen == [100, 101]
    journal(path, first)

    def resume(row):
        seen.append(row["seed"])
        return False, 4

    saved = run_cell(plan, path, CONFIG, META, resume)
    assert seen == [100, 101, 101, 102, 103]
    assert len(saved) == 4 and next(rows(path)) == first[0]


def test_report_exact_paired_counts_and_interval(plan):
    left = [result(row, i in (0, 1)) for i, row in enumerate(plan.values())]
    right = [result(row, i in (1, 2, 3), "B") for i, row in enumerate(plan.values())]
    output = compare(plan, left, reversed(right), CONFIG)
    assert output["operation"] == "offline_recomputation" and not output["simulation_run"]
    total = output["results"]["overall"]
    assert total == dict(
        episodes=4,
        a_successes=2,
        b_successes=3,
        a_rate=0.5,
        b_rate=0.75,
        b_minus_a_pp=25.0,
        absolute_gap_pp=25.0,
        a_only=1,
        b_only=2,
        b_minus_a_ci95_pp=[-50.0, 100.0],
    )
    assert output["results"]["split/clean"] == total
    assert output["results"][f"task/{TASKS_50[0]}"] == total
    assert compare(plan, left, right, CONFIG) == output
    assert compare(plan, left, left, CONFIG)["results"]["overall"]["b_minus_a_ci95_pp"] == [
        0.0,
        0.0,
    ]


def test_report_rejects_invalid_pairs(plan):
    left = [result(row, False) for row in plan.values()]
    for right in (left[:-1], [*left, left[-1]]):
        with pytest.raises(ValueError, match=r"duplicate|missing"):
            compare(plan, left, right, CONFIG)
    for change in (
        dict(seed=777),
        dict(instruction="changed"),
        dict(episode_id=7),
        dict(success=1),
        dict(protocol="other"),
        dict(stream_protocol="other"),
        dict(execute_horizon=18),
        dict(model_id="other"),
        dict(source_hw=[480, 640]),
        dict(control_protocol="other"),
        dict(strict_paired=1),
        dict(gripper_threshold=0.5),
    ):
        with pytest.raises(ValueError):
            compare(plan, left, [*left[:-1], dict(left[-1], **change)], CONFIG)


def test_report_requires_simulator_evidence(plan):
    from scripts.tools.robotwin_manifest import normalize

    valid = [result(row, True) for row in plan.values()]
    config = load_config()
    for revision in (None, "", " ", "unknown", 42, "0" * 40, "abcdef1-dirty"):
        historical = list(normalize(dict(row, robotwin_commit=revision) for row in valid))
        with pytest.raises(ValueError, match="robotwin_commit"):
            compare(plan, historical, historical, config)
        with pytest.raises(ValueError, match="different simulator"):
            compare(plan, valid, historical, config)
    with pytest.raises(ValueError, match="different simulator"):
        compare(plan, valid, [dict(row, robotwin_commit="b" * 40) for row in valid], config)
    assert compare(plan, valid, valid, config)["contract"]["robotwin_commit"] == "a" * 40


def test_full_10000_synthetic_pairs(tmp_path):
    path = tmp_path / "episode_manifest.jsonl"
    journal(
        path,
        (
            sample(i, task, split)
            for task in TASKS_50
            for split in ("clean", "random")
            for i in range(100)
        ),
    )
    expected = manifest(path, CONFIG, tasks=TASKS_50)
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    journal(a, (result(row, row["split"] == "clean") for row in expected.values()))
    journal(b, (result(row, True, "B") for row in reversed(expected.values())))
    stats = compare(expected, rows(a), rows(b), CONFIG)["results"]
    assert len(stats) == 153
    assert stats["overall"]["episodes"] == 10000
    assert stats["overall"]["b_only"] == 5000
    assert stats["overall"]["b_minus_a_ci95_pp"] == [50.0, 50.0]
    assert stats["split/random"]["b_minus_a_pp"] == 100
    assert stats["split/clean"]["b_minus_a_pp"] == 0
    print("synthetic JSONL: 10000 pairs, 100 cells, 50 tasks, 2 splits, stratified CI verified")


def test_launcher_resume_and_content_identity(tmp_path, plan, monkeypatch):
    args = SimpleNamespace(
        config=DEFAULT_CONFIG,
        policy=tmp_path / "model",
        output=tmp_path / "output",
        manifest=tmp_path / "episode_manifest.jsonl",
        subset=True,
        robotwin_root=tmp_path,
        gpus="0",
    )
    args.policy.mkdir()
    for name in (
        "policy_config.json",
        "config.json",
        "dataset_statistics.json",
        "policy.safetensors",
    ):
        (args.policy / name).write_bytes(b"initial")
    (args.policy / "policy_config.json").write_text(
        json.dumps(dict(framework=dict(ocula=dict(action_norm_mode="q99", source_hw=[720, 960]))))
    )
    identity = model_identity(args.policy)
    location = args.output / TASKS_50[0] / "clean" / "episodes.jsonl"
    saved = [dict(result(row, True, identity), robotwin_commit="unknown") for row in plan.values()]
    journal(location, saved)
    journal(args.output / "episodes.jsonl", [])
    launcher.evaluate(args)
    assert list(rows(args.output / "episodes.jsonl")) == list(rows(location))
    original = args.manifest.read_text()
    args.manifest.write_text(original.replace("lift 2", "lift XYZ"))
    with pytest.raises(ValueError, match="instruction"):
        launcher.evaluate(args)
    args.manifest.write_text(original)
    journal(location, [dict(row, robotwin_commit="different") for row in saved])
    with pytest.raises(ValueError, match="environment protocol"):
        launcher.evaluate(args)
    rejected = [dict(saved[0], success=None, expert_rejected=True), *saved[1:]]
    journal(location, rejected)
    journal(args.output / "episodes.jsonl", rejected)
    (tmp_path / "script").mkdir()
    (tmp_path / "script/eval_policy.py").touch()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(launcher, "worker", lambda *args: [["lift_pot", "clean", 1]])
    with pytest.raises(RuntimeError, match="incomplete evaluation"):
        launcher.evaluate(args)
    assert not (args.output / "episodes.jsonl").exists()
    assert list(rows(location)) == rejected
    journal(location, saved)
    (args.policy / "policy.safetensors").write_bytes(b"changed")
    assert model_identity(args.policy) != identity
    with pytest.raises(ValueError, match="model identity"):
        launcher.evaluate(args)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,GPU-A2,MIG-GPU-AS/1/2")
    assert launcher.devices("2, GPU-A2,MIG-GPU-AS/1/2") == ["2", "GPU-A2", "MIG-GPU-AS/1/2"]
    assert launcher.devices("2,3") == ["2", "3"]
    for value in ("0", "2,2", ""):
        with pytest.raises(ValueError):
            launcher.devices(value)


def test_policy_fingerprint(tmp_path):
    for name in ("config.json", "policy_config.json", "dataset_statistics.json"):
        (tmp_path / name).write_text("{}")
    with pytest.raises(FileNotFoundError, match=r"policy\.safetensors"):
        model_identity(tmp_path)
    weights = tmp_path / "policy.safetensors"
    weights.write_bytes(bytes(3 << 20))
    original = model_identity(tmp_path)
    for offset in (0, (3 << 20) - 1, 1 << 20):
        with weights.open("r+b") as stream:
            stream.seek(offset)
            stream.write(b"x")
            stream.flush()
            assert (model_identity(tmp_path) == original) == (offset == 1 << 20)
            stream.seek(offset)
            stream.write(b"\0")
    for name in (
        "processor.json",
        "chat_template.jinja",
        "merges.txt",
        "vocab.txt",
        "tokenizer.model",
    ):
        path = tmp_path / name
        path.write_bytes(b"one")
        before = model_identity(tmp_path)
        path.write_bytes(b"two")
        assert model_identity(tmp_path) != before


def test_worker_commands_and_cleanup(tmp_path, monkeypatch):
    args = SimpleNamespace(
        policy_python="policy-python",
        sim_python="sim-python",
        policy=tmp_path / "model",
        config=DEFAULT_CONFIG,
        output=tmp_path,
        robotwin_root=tmp_path / "root",
        manifest=tmp_path / "manifest",
        subset=True,
    )
    calls = []

    def start(command, cwd, env, start_new_session, pass_fds, preexec_fn):
        assert pass_fds == (lock_fd,)
        if launcher.sys.platform.startswith("linux"):
            assert callable(preexec_fn)
        assert env["CUDA_VISIBLE_DEVICES"] == "3" and start_new_session
        assert env["OMP_NUM_THREADS"] == "1" and env["TOKENIZERS_PARALLELISM"] == "false"
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            assert name not in env and name.lower() not in env
        if command[0] == args.policy_python:
            assert "--model-id" not in command
            assert (
                "scripts.serve_vla" in command
                and command[command.index("--device") + 1] == "cuda:0"
            )
            ready = command[command.index("--ready") + 1]
            ready.write_text(json.dumps(dict(model_id="tiny", url="ws://127.0.0.1:9999")))
            code = None
        else:
            assert command[0] == args.sim_python and "integrations.robotwin.task" in command
            assert command[command.index("--model-id") + 1] == "tiny"
            assert command[command.index("--robotwin-commit") + 1] == "abc"
            assert (
                command[command.index("--manifest") + 1] == args.manifest and "--subset" in command
            )
            calls.append(command[command.index("--split") + 1])
            code = 2 if len(calls) == 1 else 0
        return SimpleNamespace(
            pid=len(calls) + 1, poll=lambda: code, returncode=code, wait=lambda timeout: None
        )

    signals = []
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:9")
    monkeypatch.setattr(launcher.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(launcher.subprocess, "Popen", start)
    with launcher.exclusive(tmp_path) as lock_fd:
        failures = launcher.worker(
            args,
            "3",
            [("lift_pot", "clean"), ("lift_pot", "random")],
            "tiny",
            "abc",
            launcher.threading.Event(),
            lock_fd,
        )
    assert failures == [["lift_pot", "clean", 2]]
    assert calls == ["clean", "random"] and {pid for pid, _ in signals} == {1, 2, 3}
    assert not list(tmp_path.glob("ready-*"))


def test_startup_rejects_policy_change(tmp_path, monkeypatch):
    from integrations.robotwin import server

    ready = tmp_path / "ready.json"
    process = SimpleNamespace(poll=lambda: None)
    ready.write_text(json.dumps(dict(model_id="changed")))
    with pytest.raises(ValueError, match="policy changed"):
        launcher.wait_ready(process, ready, "original", launcher.threading.Event())

    monkeypatch.setattr("sys.argv", ["serve", "--policy", str(tmp_path), "--model-id", "original"])
    monkeypatch.setattr(server.OculaVLAPolicy, "from_pretrained", lambda *a, **kw: object())
    monkeypatch.setattr(server, "model_identity", lambda root: "changed")
    monkeypatch.setattr(server, "serve_policy", lambda *a: pytest.fail("served stale identity"))
    with pytest.raises(ValueError, match="policy changed"):
        server.main()


def test_baseline_and_ablations(plan):
    from scripts.tools.robotwin_manifest import normalize

    a = [result(row, True) for row in plan.values()]
    b = [
        dict(
            row,
            protocol="plain",
            model_id="B",
            stream_protocol=None,
            gaze_update_actions=None,
            window_mode=None,
            execute_horizon=50,
            action_norm_mode=None,
        )
        for row in a
    ]
    out = compare(plan, a, b, CONFIG)
    assert out["b"]["gaze_update_actions"] is None and out["b"]["action_norm_mode"] is None
    assert (
        compare(plan, a, [dict(r, window_mode="reset", execute_horizon=18) for r in a], CONFIG)[
            "b"
        ]["execute_horizon"]
        == 18
    )
    for change in (
        dict(source_hw=[480, 640]),
        dict(control_protocol="fixed"),
        dict(robotwin_commit="different"),
    ):
        with pytest.raises(ValueError):
            compare(plan, a, [dict(r, **change) for r in b], CONFIG)
    with pytest.raises(ValueError):
        compare(plan, a, [b[0], *[dict(r, window_mode="reset") for r in b[1:]]], CONFIG)
    historical = list(
        normalize(
            [
                dict(
                    task=r["task"],
                    split=r["split"],
                    episode=r["episode_id"],
                    seed=r["seed"],
                    instruction=r["instruction"],
                )
                for r in a
            ],
            plan,
        )
    )
    assert all(r["gaze_update_actions"] is None and r["protocol"] is None for r in historical)
    for change in (dict(seed=500), dict(instruction_protocol="baseline_native_rng")):
        with pytest.raises(ValueError, match="replacement"):
            list(normalize([dict(b[0], **change), *b[1:]], plan))


def test_rejected_slots(plan, tmp_path):
    from integrations.robotwin.rollout import ExpertRejectedError

    path = tmp_path / "episodes.jsonl"

    def execute(row):
        if row["episode_id"] == 1:
            raise ExpertRejectedError("unreachable")
        return True, 4

    saved = run_cell(plan, path, CONFIG, META, execute)
    assert len(saved) == 4
    other = [result(r, False) for r in plan.values()]
    other[2].update(expert_rejected=True, success=None)
    with pytest.raises(ValueError, match="expert_rejected"):
        compare(plan, saved.values(), other, CONFIG)
    out = compare(plan, saved.values(), other, CONFIG, allow_excluded_expert_rejects=True)
    assert out["excluded_expert_rejected"] == 2 and out["results"]["overall"]["episodes"] == 2
    assert [k[2] for k in out["excluded_slots"]] == [1, 2]
    with pytest.raises(ValueError, match="missing"):
        compare(plan, saved.values(), other[:-1], CONFIG, allow_excluded_expert_rejects=True)
    called = []
    run_cell(plan, path, CONFIG, META, lambda r: (called.append(r["seed"]) is None, 3))
    assert called == [101]


def test_exclusive_and_journal(tmp_path):
    with (
        launcher.exclusive(tmp_path),
        pytest.raises(RuntimeError, match="output directory is locked by another evaluation"),
        launcher.exclusive(tmp_path),
    ):
        pytest.fail("lock bypassed")
    path = tmp_path / "data"
    journal(path, [sample(0)])
    assert path.stat().st_mode & 0o777 == 0o644
    before = set(tmp_path.iterdir())
    with pytest.raises(TypeError):
        journal(path, [object()])
    assert before == set(tmp_path.iterdir()) and next(rows(path)) == sample(0)


def test_single_episode_aliases(tmp_path):
    from scripts.tools.robotwin_manifest import historical, normalize

    row = dict(sample(0), protocol=None, observation_protocol="plain", source_resolution=[720, 960])
    path = tmp_path / "episode.json"
    path.write_text(json.dumps(row))
    (record,) = normalize(historical(path))
    assert record["protocol"] == "plain" and record["source_hw"] == [720, 960]
    assert record["gaze_update_actions"] is None


@pytest.mark.parametrize(
    "change",
    [
        dict(episode=1),
        dict(episode=False),
        dict(source_resolution=[480, 640]),
        dict(observation_protocol="other"),
        dict(instruction_protocol="baseline_native_rng"),
        dict(replacement_seed=True),
    ],
)
def test_reject_conflicting_evidence_at_all_entry_points(tmp_path, plan, change):
    from scripts.tools.robotwin_manifest import normalize

    left = [result(row, True) for row in plan.values()]
    bad = dict(left[0], **change)
    path = tmp_path / "conflict.jsonl"
    journal(path, [bad])
    with pytest.raises(ValueError):
        manifest(path, CONFIG, subset=True)
    with pytest.raises(ValueError):
        list(normalize([bad]))
    with pytest.raises(ValueError):
        compare(plan, left, [bad, *left[1:]], CONFIG)


@pytest.mark.parametrize(
    ("alias", "value", "field", "conflict"),
    [
        ("source_resolution", [480, 640], "source_hw", [720, 960]),
        ("observation_protocol", "plain", "protocol", "other"),
    ],
)
def test_historical_metadata_respects_aliases(tmp_path, monkeypatch, alias, value, field, conflict):
    from scripts.tools.robotwin_manifest import main

    raw, meta, out = (tmp_path / name for name in ("run.json", "meta.json", "out.jsonl"))
    raw.write_text(json.dumps({alias: value, "episodes": [sample(0)]}))
    monkeypatch.setattr(
        sys, "argv", ["manifest", str(raw), "--metadata", str(meta), "--out", str(out)]
    )
    meta.write_text(json.dumps({field: conflict}))
    with pytest.raises(ValueError, match=field):
        main()
    assert not out.exists()
    meta.write_text(json.dumps({field: value}))
    main()
    assert next(rows(out))[field] == value


def test_episode_cannot_override_recorded_replacement(tmp_path):
    from scripts.tools.robotwin_manifest import historical, normalize

    path = tmp_path / "run.json"
    episode = dict(sample(0), replacement_seed=False)
    path.write_text(json.dumps(dict(replacement_seed=True, episodes=[episode])))
    with pytest.raises(ValueError, match="replacement_seed"):
        list(normalize(historical(path)))


def test_hangup_stops_and_restores(tmp_path, monkeypatch):
    import signal

    previous = signal.signal(signal.SIGHUP, signal.SIG_DFL)

    def run(args, stop, lock_fd):
        assert callable(signal.getsignal(signal.SIGHUP))
        signal.raise_signal(signal.SIGHUP)
        assert stop.is_set()

    monkeypatch.setattr(launcher, "run", run)
    try:
        launcher.evaluate(SimpleNamespace(output=tmp_path))
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL
    finally:
        signal.signal(signal.SIGHUP, previous)


def test_child_holds_lock_after_parent_close(tmp_path):
    import os
    import signal
    import sys
    import time
    from contextlib import ExitStack

    ready = tmp_path / "ready"
    script = """
import ctypes, os, sys, time
from pathlib import Path
os.fstat(int(sys.argv[2]))
sig=ctypes.c_int()
if sys.platform.startswith('linux'):
    assert ctypes.CDLL(None).prctl(2,ctypes.byref(sig),0,0,0)==0
Path(sys.argv[1]).write_text(str(sig.value))
time.sleep(30)
"""
    with ExitStack() as processes:
        with launcher.exclusive(tmp_path) as fd:
            command = [sys.executable, "-B", "-c", script, ready, str(fd)]
            child = processes.enter_context(launcher.child(command, os.environ.copy(), fd))
        for _ in range(200):
            if ready.exists() and ready.read_text():
                break
            assert child.poll() is None
            time.sleep(0.025)
        assert int(ready.read_text()) == (signal.SIGTERM if sys.platform.startswith("linux") else 0)
        with (
            pytest.raises(RuntimeError, match="locked by another evaluation"),
            launcher.exclusive(tmp_path),
        ):
            pytest.fail("child lost the directory lock")
    with launcher.exclusive(tmp_path):
        assert child.poll() is not None


def test_simulator_version(tmp_path):
    import subprocess

    root = tmp_path / "simulator"
    subprocess.run(["git", "init", "--quiet", root], check=True)
    (root / "README.md").write_text("initial")
    subprocess.run(["git", "-C", root, "add", "README.md"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            root,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "initial",
        ],
        check=True,
    )
    version = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    assert launcher.robotwin_version(root) == version
    (root / "README.md").write_text("changed")
    assert launcher.robotwin_version(root) == version + "-dirty"
    assert launcher.robotwin_version(tmp_path) == "unknown"
