"""Offline paired recomputation from two JSONL journals and one authoritative manifest."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from integrations.robotwin.rollout import (
    DEFAULT_CONFIG,
    env_contract,
    load_config,
    manifest,
    method_fields,
    rows,
    validate_records,
)
from ocula_vla.normalization import TASKS_50


def compare(
    plan, left, right, config, *, resamples=10000, seed=47, allow_excluded_expert_rejects=False
):
    """Paired percentile intervals, resampling episodes within each task and split."""
    if type(resamples) is not int or resamples < 1:
        raise ValueError("expected positive resamples")
    a, b = (validate_records(records, plan, config, comparison=True) for records in (left, right))
    first = next(iter(plan))
    revision = a[first].get("robotwin_commit")
    if (
        not isinstance(revision, str)
        or not re.fullmatch(r"[0-9a-f]{7,40}|[0-9a-f]{64}", revision)
        or not revision.strip("0")
    ):
        raise ValueError("expected a clean Git commit ID for robotwin_commit")
    if b[first].get("robotwin_commit") != revision:
        raise ValueError("different simulator revisions")
    excluded = sorted(
        slot for slot in plan if a[slot].get("expert_rejected") or b[slot].get("expert_rejected")
    )
    if excluded and not allow_excluded_expert_rejects:
        raise ValueError(f"{len(excluded)} expert_rejected slots")
    if len(excluded) == len(plan):
        raise ValueError("no valid pairs")
    rng = np.random.default_rng(seed)
    cells = defaultdict(list)
    for slot in sorted(plan.keys() - set(excluded)):
        cells[slot[:2]].append((a[slot]["success"], b[slot]["success"]))
    totals = {}
    for (task, split), pairs in cells.items():
        outcomes = np.asarray(pairs, dtype=np.int64)
        delta = outcomes[:, 1] - outcomes[:, 0]
        counts = np.bincount(delta + 1, minlength=3)
        # The three categories are A-only, tie and B-only. A multinomial
        # draw exactly resamples the paired differences with replacement.
        draws = rng.multinomial(len(delta), counts / len(delta), size=resamples)
        sampled = draws[:, 2] - draws[:, 0]
        stats = np.array([len(delta), *outcomes.sum(axis=0), counts[0], counts[2]])
        for name in ("overall", f"task/{task}", f"split/{split}", f"cell/{task}/{split}"):
            if name not in totals:
                totals[name] = (np.zeros_like(stats), np.zeros_like(sampled))
            total, bootstrap = totals[name]
            total += stats
            bootstrap += sampled

    def summary(total, bootstrap):
        n, na, nb, only_a, only_b = map(int, total)
        gap = 100 * (nb - na) / n
        return dict(
            episodes=n,
            a_successes=na,
            b_successes=nb,
            a_rate=na / n,
            b_rate=nb / n,
            b_minus_a_pp=gap,
            absolute_gap_pp=abs(gap),
            a_only=only_a,
            b_only=only_b,
            b_minus_a_ci95_pp=np.percentile(bootstrap * 100 / n, [2.5, 97.5]).tolist(),
        )

    def method(records):
        first = next(iter(records.values()))
        return dict(
            **method_fields(first),
            origins=sorted({r.get("origin", "unspecified") for r in records.values()}),
        )

    return dict(
        operation="offline_recomputation",
        simulation_run=False,
        a=method(a),
        b=method(b),
        contract=dict(env_contract(config), robotwin_commit=revision),
        excluded_expert_rejected=len(excluded),
        excluded_slots=excluded,
        bootstrap=dict(
            unit="paired_episode", strata=["task", "split"], resamples=resamples, seed=seed
        ),
        results={name: summary(*value) for name, value in sorted(totals.items())},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--subset", action="store_true", help="require exactly this subset manifest"
    )
    parser.add_argument("--allow-excluded-expert-rejects", action="store_true")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args()
    config = load_config(args.config)
    plan = manifest(args.manifest, config, subset=args.subset, tasks=TASKS_50)
    result = compare(
        plan,
        rows(args.a),
        rows(args.b),
        config,
        resamples=args.resamples,
        seed=args.seed,
        allow_excluded_expert_rejects=args.allow_excluded_expert_rejects,
    )
    result["scope"] = "subset" if args.subset else "full_10000"
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
