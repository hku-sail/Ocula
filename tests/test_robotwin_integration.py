"""Exercise real launcher signals and inherited output locks without a simulator."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from integrations.robotwin import launcher

DRIVER = """
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from integrations.robotwin import launcher

output=Path(sys.argv[1])
ignored=sys.argv[2]=="nohup"
for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
    signal.signal(sig,signal.SIG_DFL)
if ignored:
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
previous=signal.getsignal(signal.SIGHUP)

def run(args,stop,fd):
    program = "import sys, time; from pathlib import Path\\nwhile not Path(sys.argv[1]).exists(): time.sleep(0.01)"
    for cell in range(2):
        with launcher.child([sys.executable,"-B","-c",program,str(output/"continue")],
                            os.environ.copy(),fd) as child:
            (output/f"pid-{cell}").write_text(str(child.pid))
            if cell==0:
                while not (output/"continue").exists():
                    if stop.wait(0.01):
                        return
            assert not stop.is_set() and child.wait(timeout=10)==0
        (output/f"done-{cell}").touch()

launcher.run=run
launcher.evaluate(SimpleNamespace(output=output))
assert signal.getsignal(signal.SIGHUP) is previous
"""


def wait_for(condition):
    deadline = time.monotonic() + 15
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.02)


def exited(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    # A killed parent cannot reap a child waiting for init.
    status = Path(f"/proc/{pid}/stat")
    try:
        return (
            sys.platform.startswith("linux")
            and status.read_text().rsplit(")", 1)[1].split()[0] == "Z"
        )
    except FileNotFoundError:
        return True


@pytest.mark.parametrize(
    "mode",
    ["nohup", "SIGINT", "SIGTERM", "SIGHUP"]
    + (["SIGKILL"] if sys.platform.startswith("linux") else []),
)
def test_launcher_signals(tmp_path, mode):
    ready = tmp_path / "pid-0"
    with subprocess.Popen(
        [sys.executable, "-B", "-c", DRIVER, str(tmp_path), mode], start_new_session=True
    ) as proc:
        try:
            wait_for(lambda: proc.poll() is not None or (ready.exists() and ready.read_text()))
            assert proc.poll() is None
            with pytest.raises(RuntimeError, match="locked"), launcher.exclusive(tmp_path):
                pytest.fail("second launcher acquired a live lock")
            proc.send_signal(signal.SIGHUP if mode == "nohup" else getattr(signal, mode))
            if mode == "nohup":
                (tmp_path / "continue").touch()
            assert proc.wait(timeout=15) == (-signal.SIGKILL if mode == "SIGKILL" else 0)
        finally:
            if proc.poll() is None:
                proc.kill()
    count = 2 if mode == "nohup" else 0
    assert len(list(tmp_path.glob("done-*"))) == count
    for path in tmp_path.glob("pid-*"):
        pid = int(path.read_text())
        wait_for(lambda pid=pid: exited(pid))
    with launcher.exclusive(tmp_path):
        pass
