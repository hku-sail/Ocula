"""Seeds and hashes, atomic writes, run directories, distributed helpers, RNG state and W&B runs."""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import secrets
import signal
import socket
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np
import torch
import torch.distributed as dist


def seeded(seed: int, *parts: object) -> int:
    """A deterministic 60-bit seed derived from `seed` and parts with a stable repr."""
    return int(hashlib.sha256(repr((seed, *parts)).encode()).hexdigest()[:15], 16)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (every device) with `seed`."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def stable_key(*parts: object) -> str:
    """A SHA-256 hex key of the JSON-encoded parts, stable across processes."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def file_hash(path: Path | str) -> str:
    """The SHA-256 hex digest of a file's bytes."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _sync_directory(path: Path | str) -> None:
    """Flush a directory entry, so a file renamed into it survives a crash."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write(path: Path | str, data: bytes, *, mode: int = 0o600) -> None:
    """Replace `path` with `data` all at once: readers never see a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Apply the caller's requested upper bound through the process umask at creation.
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(12)}")
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(payload: Any, path: Path | str, *, mode: int = 0o600) -> None:
    """Write `payload` as indented, key-sorted JSON through atomic_write."""
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    atomic_write(path, text.encode("utf-8"), mode=mode)


def atomic_save(payload: Any, path: Path | str) -> None:
    """torch.save through atomic_write: a checkpoint is durable once this returns."""
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    atomic_write(path, buffer.getvalue())


def record_run_config(out: Path, run_config: dict, *, resume: bool, rank: int) -> None:
    """Record the run and require the same training configuration across media remounts."""
    if resume:
        saved = json.loads((out / "config.json").read_text())
        current = {**run_config, "config": dict(run_config["config"])}
        for record in (saved, current):
            record["config"].pop("media_root", None)
        if saved != current:
            raise ValueError("resume changed the configuration or the world size")
    elif rank == 0:
        atomic_json(run_config, out / "config.json")


def prepare_run_dir(out: Path | str, *, resume: bool) -> Path:
    """A new run needs a new or empty directory; a resumed one needs its `last.pt`."""
    out = Path(out)
    if resume:
        if not (out / "last.pt").is_file():
            raise FileNotFoundError(f"nothing to resume in {out}")
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; pass --resume to continue it")
    out.mkdir(parents=True, exist_ok=True)
    return out


def init_distributed(*, allow_cpu: bool = False) -> tuple[int, int, torch.device]:
    """(rank, world size, device) from the Slurm / torchrun environment."""
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", 1)))
    local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
    if not torch.cuda.is_available():
        if allow_cpu and world == 1 and rank == 0:
            return 0, 1, torch.device("cpu")
        raise RuntimeError("a CUDA GPU is required")
    count = torch.cuda.device_count()
    backend = os.environ.get("OCULA_DIST_BACKEND", "nccl")
    if backend not in ("nccl", "gloo"):
        raise ValueError("OCULA_DIST_BACKEND must be nccl or gloo")
    replicas = int(os.environ.get("OCULA_RANKS_PER_GPU", "1"))
    if replicas < 1 or (replicas > 1 and backend != "gloo"):
        raise ValueError("multiple ranks per GPU require the explicit gloo runtime")
    device = torch.device("cuda", 0 if count == 1 else local % count)
    if count > 1 and local >= count * replicas:
        raise ValueError("local rank exceeds the declared GPU replicas")
    torch.cuda.set_device(device)
    if world > 1:
        options = dict(device_id=device) if backend == "nccl" else {}
        dist.init_process_group(
            backend, rank=rank, world_size=world, timeout=timedelta(hours=1), **options
        )
    return rank, world, device


@contextmanager
def distributed_run(
    out: Path | str, *, resume: bool = False
) -> Iterator[tuple[int, int, torch.device]]:
    """Rank zero prepares the run directory. Only clean exits wait for all peers."""
    rank, world, device = init_distributed()
    if rank == 0:
        prepare_run_dir(out, resume=resume)
    if world > 1:
        dist.barrier()
    yield rank, world, device
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


class StopRequest:
    """Set by SIGTERM or SIGUSR1, so a run saves and stops after its current update."""

    def __init__(self) -> None:
        self.requested = False
        self.previous = {
            sig: signal.signal(sig, self._request) for sig in (signal.SIGTERM, signal.SIGUSR1)
        }

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)

    def _request(self, signum: int, frame: FrameType | None) -> None:
        self.requested = True


def any_rank(flag: bool, device: torch.device) -> bool:
    """Whether `flag` is set on any rank."""
    return max_over_ranks(float(flag), device) > 0


def max_over_ranks(value: float, device: torch.device) -> float:
    """The largest `value` on any rank (in float64)."""
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return float(tensor)


def gather(records: list, world: int) -> list:
    """Every rank's `records`, concatenated in rank order."""
    if world == 1:
        return records
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, records)
    return [row for group in gathered for row in group]


def average_gradients(parameters: Sequence[torch.Tensor]) -> None:
    """Average gradients over ranks in one flat all-reduce; a missing gradient counts as zero."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    flat = torch.cat(
        [(torch.zeros_like(p) if p.grad is None else p.grad).flatten() for p in parameters]
    )
    dist.all_reduce(flat)
    flat /= dist.get_world_size()
    offset = 0
    for p in parameters:
        p.grad = flat[offset : offset + p.numel()].view_as(p).clone()
        offset += p.numel()


def capture_rng(device: torch.device) -> dict:
    """This process's random states: torch (CPU and the CUDA device), Python and NumPy."""
    kind, keys, position, has_gauss, gauss = np.random.get_state()
    return dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        python=random.getstate(),
        numpy=dict(
            name=kind,
            keys=torch.from_numpy(keys.astype(np.int64)),
            position=int(position),
            has_gauss=int(has_gauss),
            cached_gaussian=float(gauss),
        ),
    )


def restore_rng(state: dict, device: torch.device) -> None:
    """Restore a capture_rng state, so a resumed run continues exactly."""
    torch.set_rng_state(state["cpu"])
    random.setstate(state["python"])
    saved = state["numpy"]
    np.random.set_state(
        (
            saved["name"],
            saved["keys"].numpy().astype(np.uint32),
            saved["position"],
            saved["has_gauss"],
            saved["cached_gaussian"],
        )
    )
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


_WANDB_HOST = ("api.wandb.ai", 443)


def _wandb_reachable(timeout: float = 5.0) -> bool:
    """Whether the W&B API accepts a TCP connection within `timeout`, name lookup included (in a
    daemon thread, since a node without DNS can block wandb.init indefinitely)."""
    result: list[bool] = []

    def probe() -> None:
        try:
            socket.create_connection(_WANDB_HOST, timeout=timeout).close()
            result.append(True)
        except OSError:
            result.append(False)

    thread = threading.Thread(target=probe, daemon=True)
    thread.start()
    thread.join(timeout)
    return bool(result and result[0])


def wandb_run(project: str | None, group: str | None, out: Path, config: dict) -> Any:
    """A W&B run for the training directory `out` (resumed by its id), or None without a project or
    credentials. Fail-open: an unreachable API switches the run offline (sync it later); a run that
    cannot start prints a warning line and the training goes on without it."""
    if not project or not os.environ.get("WANDB_API_KEY"):
        return None
    if (
        os.environ.get("WANDB_MODE", "online") not in ("offline", "disabled")
        and not _wandb_reachable()
    ):
        os.environ["WANDB_MODE"] = "offline"
        print(json.dumps(dict(wandb="offline", reason=f"{_WANDB_HOST[0]} unreachable")), flush=True)
    try:
        import wandb

        return wandb.init(
            project=project,
            entity=os.environ.get("WANDB_ENTITY") or None,
            group=group or None,
            name=out.name,
            id=hashlib.sha256(str(out.resolve()).encode()).hexdigest()[:16],
            resume="allow",
            dir=str(out),
            config=config,
            settings=wandb.Settings(console="off"),
        )
    except Exception as error:  # monitoring must never stop a training
        print(
            json.dumps(dict(wandb="disabled", reason=f"{type(error).__name__}: {error}")),
            flush=True,
        )
        return None


def wandb_log(run: Any, metrics: dict, step: int) -> Any:
    """Log `metrics` to the W&B `run` at `step`: the run, or None once logging fails (with a
    warning line), so the training goes on without it."""
    if run is None:
        return None
    try:
        run.log(metrics, step=step)
    except Exception as error:  # monitoring must never stop a training
        print(
            json.dumps(dict(wandb="disabled", reason=f"{type(error).__name__}: {error}")),
            flush=True,
        )
        return None
    return run
