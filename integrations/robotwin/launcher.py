"""Launch one persistent policy per GPU and isolated classic simulator workers."""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

from ocula_vla.normalization import TASKS_50

from .rollout import (
    DEFAULT_CONFIG,
    journal,
    load_config,
    manifest,
    model_identity,
    rows,
    validate_records,
)

ROOT = Path(__file__).resolve().parents[2]


def devices(value):
    ids = [token.strip() for token in value.split(",")]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("expected distinct GPU identifiers")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not set(ids) <= {item.strip() for item in visible.split(",")}:
        raise ValueError("requested device outside allocation")
    return ids


def robotwin_version(root):
    args = ["git", "--no-optional-locks", "-C", root, "describe", "--always", "--dirty"]
    if (root / ".git").exists():
        with suppress(OSError, subprocess.CalledProcessError):
            return subprocess.check_output([*args, "--abbrev=40", "--exclude=*"], text=True).strip()
    return "unknown"


@contextmanager
def exclusive(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"output directory is locked by another evaluation: {output}"
            ) from error
        # Closing our descriptor leaves the lock held until the last child exits.
        yield lock.fileno()


# Resolve the native function before forking from the worker pool.
_PRCTL = ctypes.CDLL(None).prctl if sys.platform.startswith("linux") else None
_PR_SET_PDEATHSIG = 1


@contextmanager
def child(command, env, lock_fd):
    parent = os.getpid()

    def arm_parent_signal():
        if _PRCTL(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0) or os.getppid() != parent:
            os._exit(1)

    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        start_new_session=True,
        pass_fds=(lock_fd,),
        preexec_fn=arm_parent_signal if _PRCTL is not None else None,
    )
    try:
        yield process
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        # A leader may exit before its descendants.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


def wait_ready(process, ready, identity, stop, timeout=600):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if stop.is_set() or process.poll() is not None:
            raise RuntimeError("policy startup interrupted")
        if ready.is_file():
            data = json.loads(ready.read_text())
            if data["model_id"] != identity:
                raise ValueError("policy changed while starting")
            return data["url"]
        stop.wait(0.25)
    raise TimeoutError("policy startup timed out")


def worker(args, gpu, cells, identity, commit, stop, lock_fd):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
    )
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        env.pop(name, None)
        env.pop(name.upper(), None)
    ready = args.output / f"ready-{uuid.uuid4().hex}.json"
    policy = [
        args.policy_python,
        "-m",
        "scripts.serve_vla",
        "--policy",
        args.policy,
        "--config",
        args.config,
        "--port",
        "0",
        "--device",
        "cuda:0",
        "--ready",
        ready,
    ]
    failures = []
    if stop.is_set():
        return failures
    try:
        with child(policy, env, lock_fd) as server:
            url = wait_ready(server, ready, identity, stop)
            for task, split in cells:
                if stop.is_set():
                    break
                command = [
                    args.sim_python,
                    "-m",
                    "integrations.robotwin.task",
                    "--robotwin-root",
                    args.robotwin_root,
                    "--manifest",
                    args.manifest,
                    "--config",
                    args.config,
                    "--url",
                    url,
                    "--model-id",
                    identity,
                    "--robotwin-commit",
                    commit,
                    "--task",
                    task,
                    "--split",
                    split,
                    "--output",
                    args.output / task / split,
                ]
                if args.subset:
                    command.append("--subset")
                with child(command, env, lock_fd) as sim:
                    while sim.poll() is None:
                        if stop.wait(0.25):
                            break
                        if server.poll() is not None:
                            raise RuntimeError("policy exited during simulation")
                    if sim.returncode:
                        failures.append([task, split, sim.returncode])
    except BaseException:
        stop.set()
        raise
    finally:
        ready.unlink(missing_ok=True)
        ready.with_suffix(".tmp").unlink(missing_ok=True)
    return failures


def evaluate(args):
    stop = threading.Event()

    def interrupt(*_):
        stop.set()

    with exclusive(args.output) as lock_fd:
        previous = {
            s: signal.signal(s, interrupt)
            for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
            if signal.getsignal(s) is not signal.SIG_IGN
        }
        try:
            run(args, stop, lock_fd)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def run(args, stop, lock_fd):
    config = load_config(args.config)
    plan = manifest(args.manifest, config, subset=args.subset, tasks=TASKS_50)
    identity = model_identity(args.policy)
    cells = {k[:2] for k in plan}
    policy_config = json.loads((args.policy / "policy_config.json").read_text())["framework"][
        "ocula"
    ]
    mode = policy_config["action_norm_mode"]
    if mode not in ("q99", "min_max") or policy_config["source_hw"] != config["source_hw"]:
        raise ValueError("unexpected policy normalization or resolution")

    config["robotwin_commit"] = robotwin_version(args.robotwin_root)

    def collect(complete):
        records = []
        for path in sorted(args.output.glob("*/*/episodes.jsonl")):
            cell = path.parent.parent.name, path.parent.name
            if cell not in cells:
                raise ValueError(f"unexpected result cell {cell}")
            for row in rows(path):
                if (row.get("task"), row.get("split")) != cell:
                    raise ValueError(f"misplaced result in {path}")
                records.append(row)
        return validate_records(
            records, plan, config, model_id=identity, norm_mode=mode, complete=complete
        )

    saved = collect(False)
    combined = args.output / "episodes.jsonl"
    failures = []
    pending = sorted({k[:2] for k in plan if k not in saved or saved[k].get("expert_rejected")})
    if pending and not stop.is_set():
        if not (args.robotwin_root / "script/eval_policy.py").is_file():
            raise FileNotFoundError("classic RoboTwin script/eval_policy.py required")
        gpus = devices(args.gpus)[: len(pending)]
        # A failed retry must not leave a stale aggregate beside updated task journals.
        combined.unlink(missing_ok=True)
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures = [
                pool.submit(
                    worker,
                    args,
                    gpu,
                    pending[i :: len(gpus)],
                    identity,
                    config["robotwin_commit"],
                    stop,
                    lock_fd,
                )
                for i, gpu in enumerate(gpus)
            ]
            for future in futures:
                failures.extend(future.result())
    results = collect(False)
    missing = sorted(plan.keys() - results.keys())
    rejected = sorted(k for k, r in results.items() if r.get("expert_rejected"))
    status = dict(
        missing=missing,
        expert_rejected=rejected,
        failed_cells=failures,
        interrupted=stop.is_set(),
        valid=len(results) - len(rejected),
    )
    journal(args.output / "status.json", [status])
    if not missing and not failures and not stop.is_set():
        journal(combined, [results[k] for k in sorted(results)])
    if missing or rejected or failures or stop.is_set():
        raise RuntimeError(f"incomplete evaluation, see {args.output / 'status.json'}")
    print(f"simulation: {len(results)} verified records, {len(saved)} resumed, {combined}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("robotwin-root", "policy-python", "sim-python", "policy", "manifest", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--gpus", required=True)
    parser.add_argument(
        "--subset", action="store_true", help="score exactly the supplied subset manifest"
    )
    args = parser.parse_args()
    for key, path in vars(args).items():
        if isinstance(path, Path):
            vars(args)[key] = path.expanduser().absolute()
    evaluate(args)
