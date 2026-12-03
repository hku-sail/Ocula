"""The training CLIs pass the configuration, overrides and run arguments through and set the
launch's numeric settings."""

import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

import scripts.train_reader as reader_cli
from scripts import train_predictor as cli


def test_train_entry_preserves_complete_run_arguments(monkeypatch, tmp_path):
    config = object()
    loaded, trained = [], []

    def load(kind, path, overrides):
        loaded.append((kind, path, overrides))
        return config

    def train(value, output, *, resume, stop_after):
        trained.append((value, output, resume, stop_after))

    path, output = tmp_path / "configuration.yaml", tmp_path / "run"
    monkeypatch.setattr(cli, "load_config", load)
    monkeypatch.setattr(cli, "train_predictor", train)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_predictor.py",
            "--config",
            str(path),
            "--out",
            str(output),
            "--resume",
            "steps=10000",
            "batch_videos=16",
        ],
    )
    cli.main()
    assert loaded == [(cli.PredictorConfig, path, ["steps=10000", "batch_videos=16"])]
    assert trained == [(config, output, True, 0)]


@pytest.fixture
def launch_numerics(monkeypatch):
    """The process-wide numeric settings, restored after an entry point has set them."""
    monkeypatch.setattr(
        os, "environ", {k: v for k, v in os.environ.items() if k != "CUBLAS_WORKSPACE_CONFIG"}
    )
    saved = (
        torch.get_num_threads(),
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )
    yield
    torch.set_num_threads(saved[0])
    torch.use_deterministic_algorithms(saved[1])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[2:]


@pytest.mark.parametrize("entry", ["reader", "predictor"])
def test_entries_set_the_launch_numerics_and_wrap_the_compiled_flow(
    entry, launch_numerics, monkeypatch, tmp_path, capsys
):
    cli_module = reader_cli if entry == "reader" else cli
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
    flows, seen = [], []

    @contextmanager
    def flow():
        flows.append(True)
        yield SimpleNamespace(stats=dict(calls=1))

    def train(*args, **kwargs):
        seen.append(
            (
                bool(flows),
                os.environ["CUBLAS_WORKSPACE_CONFIG"],
                torch.get_num_threads(),
                torch.are_deterministic_algorithms_enabled(),
                torch.backends.cudnn.deterministic,
                torch.backends.cudnn.benchmark,
            )
        )

    monkeypatch.setattr(cli_module, "load_config", lambda *args: object())
    monkeypatch.setattr(cli_module, "optimized_flow", flow)
    monkeypatch.setattr(
        cli_module, "train_reader" if entry == "reader" else "train_predictor", train
    )
    argv = ["entry", "--config", "c.yaml", "--out", str(tmp_path / "run"), "--compiled-flow"]
    monkeypatch.setattr(sys, "argv", argv)
    cli_module.main()
    deterministic = entry == "reader"
    assert flows == [True]
    assert seen == [(True, ":4096:8", 1, deterministic, deterministic, not deterministic)]
    assert '"compiled_flow_final": {"calls": 1}' in capsys.readouterr().out


@pytest.mark.parametrize("entry", ["reader", "predictor"])
def test_media_root_flag_passes_a_literal_filesystem_path(entry, launch_numerics, monkeypatch):
    module = reader_cli if entry == "reader" else cli
    config = (
        "configs/reader/warp.yaml" if entry == "reader" else "configs/predictor/ranked_set.yaml"
    )
    roots = []
    monkeypatch.setattr(
        module, f"train_{entry}", lambda config, *a, **k: roots.append(config.media_root)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--config",
            config,
            "--out",
            "run",
            "--media-root",
            "disk #2",
            "media_root=other",
        ],
    )
    module.main()
    assert roots == ["disk #2"]
