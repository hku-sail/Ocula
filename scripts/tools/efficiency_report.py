r"""Summarize scripts/profile_efficiency.py profiles for the paper's efficiency table. Per read:
the mean over the sample's questions of each question's median over the timed rounds, with a 95%
interval from the set-stratified bootstrap of configs/eval/efficiency.yaml, and its ratio to the
panel's anchor (Uniform) on the same questions and draws.

- observation: latency per observation, its read, selection and Predictor step (ms); split into
  vision (the read) and selector (selection or Predictor step);
- response: from the question to the answer, clip-level selection and the Reader (ms);
- GFLOPs per observation of the visual stages, peak memory (GiB) and reader tokens per question;
- the GPU's lowest and median SM clock and highest temperature over the questions.

    python -m scripts.tools.efficiency_report OUT/frozen OUT/gaze --out efficiency.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ocula.config import load_yaml
from ocula.utils import atomic_write


def question(record: dict) -> dict:
    """One question's quantities, each the median over its timed rounds."""
    n, flops = record["observations"], record["flops"]

    def median(value) -> float:
        return float(np.median([value(r) for r in record["rounds"]]))

    return dict(
        observation=median(lambda r: (r["acquire"] + r["select"] + r["control"]) / n) * 1e3,
        vision=median(lambda r: r["acquire"] / n) * 1e3,
        selector=median(lambda r: (r["select"] + r["control"]) / n) * 1e3,
        response=median(lambda r: r["clip_select"] + r["answer"]) * 1e3,
        gflops=(flops["acquire"] + flops["select"] + flops["control"]) / n / 1e9,
        memory=record["memory"]["peak_bytes"] / 2**30,
        tokens=record["reader_tokens"],
    )


def clocks(records: list[dict]) -> dict:
    """The SM clock (MHz) and temperature (C) nvidia-smi read after every question."""
    states = [r["gpu"].split(", ") for r in records]
    sm, temperature = [int(s[2].split()[0]) for s in states], [int(s[4]) for s in states]
    return dict(sm_min=min(sm), sm_median=float(np.median(sm)), temperature_max=max(temperature))


def summary(path: Path, statistics: dict, anchor: str) -> dict:
    """Every read of one panel: means, intervals, ratios to the anchor and the checks."""
    profiles = [json.loads(p.read_text()) for p in sorted(path.glob("*.json"))]
    base = next((p for p in profiles if p["read"] == anchor), None)
    if base is None:
        raise ValueError(f"{path}: no profile of the anchor {anchor}")
    for profile in profiles:  # a ratio to the anchor holds only within one profiling run
        if any(profile[k] != base[k] for k in ("sample", "code", "environment")):
            raise ValueError(f"{profile['read']}: not profiled in the run of {anchor}")
    uids = [r["uid"] for r in base["records"]]
    sets = np.array([r["set"] for r in base["records"]])
    rng = np.random.default_rng(statistics["seed"])
    strata = [np.flatnonzero(sets == s) for s in np.unique(sets)]
    draws = np.stack(
        [
            np.concatenate([rng.choice(ix, len(ix)) for ix in strata])
            for _ in range(statistics["resamples"])
        ]
    )

    def table(profile):
        rows = {r["uid"]: question(r) for r in profile["records"]}
        if list(rows) != uids:
            raise ValueError(f"{profile['read']}: profiled other questions than {anchor}")
        return {k: np.array([rows[u][k] for u in uids]) for k in rows[uids[0]]}

    reference = table(base)
    out = {}
    for profile in profiles:
        values = table(profile)
        means = {}
        for name, v in values.items():
            boot = v[draws].mean(1)
            means[name] = dict(mean=float(v.mean()), ci=np.percentile(boot, [2.5, 97.5]).tolist())
            if reference[name].mean() > 0:  # a ratio to the anchor's zero selector is undefined
                ratio = boot / reference[name][draws].mean(1)
                means[name].update(
                    ratio=float(v.mean() / reference[name].mean()),
                    ratio_ci=np.percentile(ratio, [2.5, 97.5]).tolist(),
                )
        records = profile["records"]
        out[profile["read"]] = dict(
            panel=profile["panel"],
            runtime=profile["runtime"],
            questions=len(records),
            stable=all(r["stable"] for r in records),
            flops_pass_agrees=all(r["flops_prediction"] == r["prediction"] for r in records),
            gpu=clocks(records),
            **means,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("panels", nargs="+", type=Path, help="profile directories, one per panel")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval/efficiency.yaml"),
        help="the cost protocol YAML (statistics and anchor)",
    )
    parser.add_argument("--out", type=Path, help="also write the summary to this JSON file")
    args = parser.parse_args()
    config = load_yaml(args.config)
    result = {str(p): summary(p, config["statistics"], config["anchor"]) for p in args.panels}
    for panel, reads in result.items():
        print(panel)
        for read, s in reads.items():
            line = "  ".join(
                f"{k} {s[k]['mean']:.2f}" + (f" (x{s[k]['ratio']:.2f})" if "ratio" in s[k] else "")
                for k in ("observation", "vision", "selector", "response", "gflops", "memory")
            )
            checks = "ok" if s["stable"] and s["flops_pass_agrees"] else "CHECK"
            print(f"  {read:40s} n={s['questions']} {checks}  {line}")
    if args.out:
        atomic_write(args.out, (json.dumps(result, indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
