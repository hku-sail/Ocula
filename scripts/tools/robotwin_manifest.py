"""Build a baseline manifest or normalize historical JSON and JSONL episode records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from integrations.robotwin.protocol import require_equal
from integrations.robotwin.rollout import FIELD_ALIASES, KEY, POLICY_KEYS, journal, key, rows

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


def _merge_fields(metadata, record):
    """Fill missing fields without overwriting evidence from either source."""
    merged = dict(metadata)
    for name, value in record.items():
        if merged.get(name) is None:
            merged[name] = value
        elif value is not None:
            require_equal(merged[name], value, f"metadata for {name}")
    return merged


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
        yield _merge_fields(source, episode)


def normalize(records, baseline=None):
    seen = set()
    seeds = set()
    for raw in records:
        row = dict(raw)
        for field, alias in FIELD_ALIASES.items():
            if row.get(field) is None and alias in row:
                row[field] = row[alias]
        identity = key(row)
        slot = identity[:3]
        if slot in seen or (*slot[:2], identity[3]) in seeds:
            raise ValueError(f"duplicate slot or seed {slot}")
        seen.add(slot)
        seeds.add((*slot[:2], identity[3]))
        if baseline is not None:
            original = baseline.get(slot)
            if original is None or key(original) != identity:
                raise ValueError(
                    f"non-baseline replacement seed or instruction at {slot}: {identity[3]}"
                )
        out = {k: row.get(k) for k in (*KEY, *ENV_FIELDS, *POLICY_KEYS, "success")}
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
                yield _merge_fields(extra, row)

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
