"""Exercise early closure while workers are sending tensor storage handles."""

import os
import subprocess
import sys

import pytest

PROBE = """
import os
import signal
import sys
from pathlib import Path

import torch

from ocula.robotics.data import step_batches


def sample(step):
    assert signal.getsignal(signal.SIGTERM) != signal.SIG_IGN
    assert signal.getsignal(signal.SIGUSR1) != signal.SIG_IGN
    (Path(sys.argv[1]) / str(os.getpid())).touch()
    return [torch.full((128, 128), step) for _ in range(24)]


if __name__ == "__main__":
    for step, tensors in enumerate(step_batches(sample, 0, 100, 2, 3)):
        assert all(t[0, 0] == step for t in tensors)
        if step == 1:
            break
"""


@pytest.mark.parametrize("tempdir", [None, "/tmp"])
def test_early_break_with_prefetched_tensors(tmp_path, tempdir):
    script = tmp_path / "probe.py"
    script.write_text(PROBE)
    workers = tmp_path / "workers"
    workers.mkdir()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    if tempdir:
        env["TMPDIR"] = tempdir
    proc = subprocess.run(
        [sys.executable, "-B", str(script), str(workers)],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    for marker in (
        "Directory not empty",
        "terminate called",
        "Aborted",
        "SIGABRT",
        "Traceback",
        "leaked semaphore",
    ):
        assert marker not in proc.stderr, proc.stderr
    pids = list(workers.iterdir())
    assert len(pids) == 2
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid.name), 0)
