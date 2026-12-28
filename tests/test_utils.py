"""ocula.utils: device placement and backend contracts without allocating a GPU, the resume
guard and fail-open W&B logging."""

import os
import signal

import pytest
import torch

from ocula import utils


@pytest.fixture
def distributed_env(monkeypatch):
    for name in (
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "SLURM_PROCID",
        "SLURM_NTASKS",
        "SLURM_LOCALID",
        "OCULA_DIST_BACKEND",
        "OCULA_RANKS_PER_GPU",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    devices, groups = [], []
    monkeypatch.setattr(torch.cuda, "set_device", devices.append)
    monkeypatch.setattr(utils.dist, "init_process_group", lambda *a, **kw: groups.append((a, kw)))
    return devices, groups


@pytest.mark.parametrize("rank", [0, 3, 4, 7, 8, 15])
def test_gloo_replicas_use_all_four_visible_gpus(monkeypatch, distributed_env, rank):
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("LOCAL_RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("OCULA_DIST_BACKEND", "gloo")
    monkeypatch.setenv("OCULA_RANKS_PER_GPU", "4")
    actual_rank, world, device = utils.init_distributed()
    assert (actual_rank, world, device.index) == (rank, 16, rank % 4)
    devices, groups = distributed_env
    assert devices == [device]
    assert groups[0][0] == ("gloo",)
    assert "device_id" not in groups[0][1]


def test_nccl_initializes_on_the_selected_device(monkeypatch, distributed_env):
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert utils.init_distributed() == (0, 4, torch.device("cuda", 0))
    assert distributed_env[1][0][0] == ("nccl",)
    assert distributed_env[1][0][1]["device_id"] == torch.device("cuda", 0)


def test_single_process_cpu_fallback_is_opt_in_and_rejects_multiprocess(
    monkeypatch, distributed_env
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA GPU is required"):
        utils.init_distributed()
    assert utils.init_distributed(allow_cpu=True) == (0, 1, torch.device("cpu"))
    assert not distributed_env[0] and not distributed_env[1]
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(RuntimeError, match="CUDA GPU is required"):
        utils.init_distributed(allow_cpu=True)


def test_multiple_replicas_reject_nccl(monkeypatch, distributed_env):
    monkeypatch.setenv("OCULA_RANKS_PER_GPU", "2")
    with pytest.raises(ValueError, match="gloo"):
        utils.init_distributed()
    assert not distributed_env[1]


def test_undeclared_extra_local_rank_is_rejected(monkeypatch, distributed_env):
    monkeypatch.setenv("LOCAL_RANK", "4")
    monkeypatch.setenv("WORLD_SIZE", "8")
    with pytest.raises(ValueError, match="local rank"):
        utils.init_distributed()
    assert not distributed_env[1]


def test_slurm_per_task_gpu_mask_uses_device_zero(monkeypatch, distributed_env):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setenv("SLURM_PROCID", "3")
    monkeypatch.setenv("SLURM_LOCALID", "3")
    monkeypatch.setenv("SLURM_NTASKS", "4")
    assert utils.init_distributed() == (3, 4, torch.device("cuda", 0))


@pytest.mark.parametrize("sig", [signal.SIGUSR1, signal.SIGTERM])
def test_slurm_stop_at_update_boundary(monkeypatch, distributed_env, sig):
    monkeypatch.setenv("SLURM_PROCID", "1")
    monkeypatch.setenv("SLURM_LOCALID", "1")
    monkeypatch.setenv("SLURM_NTASKS", "2")
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "29500")
    assert utils.init_distributed() == (1, 2, torch.device("cuda", 1))
    options = distributed_env[1][0][1]
    assert (options["rank"], options["world_size"]) == (1, 2)
    previous = signal.getsignal(sig)
    with utils.StopRequest() as stop:
        assert not stop.requested
        signal.raise_signal(sig)
        assert stop.requested
    assert signal.getsignal(sig) == previous


def test_a_failing_wandb_log_disables_logging_instead_of_stopping_the_run(capsys):
    class Run:
        def log(self, metrics, step):
            raise RuntimeError("no network")

    assert utils.wandb_log(None, dict(loss=1.0), 3) is None
    assert utils.wandb_log(Run(), dict(loss=1.0), 3) is None
    assert '"wandb": "disabled"' in capsys.readouterr().out


def test_a_resume_must_keep_the_recorded_configuration(tmp_path):
    original = dict(config=dict(lr=1.0, media_root="old"), world=1)
    utils.record_run_config(tmp_path, original, resume=False, rank=0)
    for root in ("new", None):
        relocated = dict(config=dict(lr=1.0, media_root=root), world=1)
        utils.record_run_config(tmp_path, relocated, resume=True, rank=0)
        assert relocated["config"]["media_root"] == root
    for changed in (dict(config=dict(lr=1.0), world=2), dict(config=dict(lr=0.5), world=1)):
        with pytest.raises(ValueError, match="resume changed"):
            utils.record_run_config(tmp_path, changed, resume=True, rank=1)


@pytest.mark.parametrize("mask", [0o002, 0o022, 0o077])
def test_atomic_json_respects_umask(tmp_path, mask):
    path = tmp_path / "metadata.json"
    previous = os.umask(mask)
    try:
        utils.atomic_json({}, path, mode=0o644)
        assert path.stat().st_mode & 0o777 == 0o644 & ~mask
        utils.atomic_json({}, path)
        assert path.stat().st_mode & 0o777 == 0o600
    finally:
        os.umask(previous)
