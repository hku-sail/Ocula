"""The cost report (scripts/tools/efficiency_report.py) compares each read with its panel's anchor
and refuses reads profiled in another run."""

import json

import pytest

from scripts import evaluate as public
from scripts.tools import efficiency_report

ANCHOR = "pair:0.3s@256:16384"


def write_profile(directory, read, seconds, started="t"):
    rounds = [dict(acquire=seconds, select=0.0, control=0.0, clip_select=0.0, answer=0.1)]
    records = [
        dict(
            uid=f"q{i}",
            set=f"s{i % 2}",
            observations=2,
            reader_tokens=32,
            flops=dict(acquire=4e9, select=0.0, control=0.0, clip_select=0.0, answer=1e12),
            rounds=rounds,
            memory=dict(peak_bytes=2**30),
            stable=True,
            prediction="A",
            flops_prediction="A",
            gpu="NVIDIA L40S, 580.159.04, 2475 MHz, 2520 MHz, 32, 138.10 W, 20589 MiB",
        )
        for i in range(4)
    ]
    payload = dict(
        read=read,
        panel="p",
        runtime=dict(name="reference"),
        sample=dict(sha256="s"),
        code=dict(profiler="c"),
        environment=dict(started=started, finished="t"),
        records=records,
    )
    (directory / f"{public.read_name(read)}.json").write_text(json.dumps(payload))


def test_the_report_compares_each_read_with_the_anchor(tmp_path):
    write_profile(tmp_path, ANCHOR, 0.02)
    write_profile(tmp_path, f"{ANCHOR}#x2", 0.06)
    reads = efficiency_report.summary(tmp_path, dict(seed=0, resamples=50), ANCHOR)
    dense = reads[f"{ANCHOR}#x2"]
    assert dense["observation"]["mean"] == pytest.approx(30.0)
    assert dense["observation"]["ratio"] == pytest.approx(3.0)
    assert dense["gflops"]["mean"] == pytest.approx(2.0) and dense["stable"]
    assert "ratio" not in dense["selector"]
    assert dense["gpu"] == dict(sm_min=2475, sm_median=2475.0, temperature_max=32)


def test_the_report_refuses_a_read_profiled_in_another_run(tmp_path):
    write_profile(tmp_path, ANCHOR, 0.02)
    write_profile(tmp_path, f"{ANCHOR}#x2", 0.06, started="another job")
    with pytest.raises(ValueError, match="not profiled in the run of"):
        efficiency_report.summary(tmp_path, dict(seed=0, resamples=50), ANCHOR)
