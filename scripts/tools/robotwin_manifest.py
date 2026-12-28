"""Build a baseline manifest or normalize historical JSON and JSONL episode records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from integrations.robotwin.rollout import KEY, POLICY_KEYS, journal, key, rows

ENV_FIELDS = (
    "strict_paired",
    "control_protocol",
    "source_hw",
    "cameras",
    "image_format",
    "action_space",
    "include_state",
    "robotwin_commit",
)


def historical(path):
    if path.suffix == ".jsonl":
        yield from rows(path)
        return
    source = json.loads(path.read_text())
    if isinstance(source, list):
        yield from source
        return
    if "episodes" not in source:
        yield source
        return
    episodes = source.pop("episodes")
    for episode in episodes:
        yield {**source, **episode}


def normalize(records, baseline=None):
    seen = set()
    seeds = set()
    for raw in records:
        row = dict(raw)
        if "episode" in row and row.setdefault("episode_id", row["episode"]) != row["episode"]:
            raise ValueError("conflicting episode identifiers")
        identity = key(row)
        slot = identity[:3]
        if slot in seen or (*slot[:2], identity[3]) in seeds:
            raise ValueError(f"duplicate slot or seed {slot}")
        seen.add(slot)
        seeds.add((*slot[:2], identity[3]))
        replacement = bool(
            row.get("replacement_seed") or row.get("instruction_protocol") == "baseline_native_rng"
        )
        if baseline is not None:
            original = baseline.get(slot)
            if original is None or key(original) != identity:
                raise ValueError(
                    f"non-baseline replacement seed or instruction at {slot}: {identity[3]}"
                )
        if replacement:
            raise ValueError(f"marked non-baseline replacement at {slot}: {identity[3]}")
        out = {k: row.get(k) for k in (*KEY, *ENV_FIELDS, *POLICY_KEYS, "success")}
        out["source_hw"] = row.get("source_hw") or row.get("source_resolution")
        out["protocol"] = row.get("protocol") or row.get("observation_protocol")
        out.update(
            expert_rejected=row.get("expert_rejected", False),
            origin="historical",
            replacement_seed=False,
        )
        yield out
    if not seen or (baseline is not None and seen != baseline.keys()):
        raise ValueError("empty or incomplete historical log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--baseline", type=Path, help="reference five-field manifest")
    parser.add_argument("--metadata", type=Path, help="JSON with documented run-level facts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path)
    args = parser.parse_args()
    extra = json.loads(args.metadata.read_text()) if args.metadata else {}
    if extra.keys() - set(ENV_FIELDS + POLICY_KEYS):
        parser.error("metadata must contain only environment or method fields")

    def records():
        for path in args.inputs:
            for row in historical(path):
                if any(k in row and row[k] != v for k, v in extra.items()):
                    raise ValueError("metadata contradicts a recorded value")
                yield {**extra, **row}

    baseline = None
    if args.baseline:
        baseline = {key(r)[:3]: r for r in normalize(rows(args.baseline))}
    data = list(normalize(records(), baseline))
    journal(args.out, data)
    if args.manifest_out:
        journal(args.manifest_out, ({k: r[k] for k in KEY} for r in data))
    print(f"{len(data)} episodes, no marked substitutions, baseline checked={baseline is not None}")


if __name__ == "__main__":
    main()
