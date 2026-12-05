r"""Derive a cleaned Reader FIT manifest, preserving all clocks and evaluation rows.

    python -m scripts.data.build_clean_reader_manifest --source MANIFEST --out CLEAN.json \
        --audit AUDIT.json
"""

import argparse
from collections import Counter
from pathlib import Path

from ocula.data.acquisition import contract_hash, load_acquisition_manifest
from ocula.data.qa_schedule import CompleteQASchedule, clean_training_records
from ocula.utils import atomic_json

SEED, BATCH_VIDEOS = 47, 16  # as configs/reader/warp.yaml


def build(source: Path, output: Path, audit_path: Path) -> dict:
    if output.exists() or audit_path.exists():
        raise FileExistsError("derived manifest and audit paths must be new")
    manifest = load_acquisition_manifest(source)
    decisions = []
    before = Counter()
    after = Counter()
    for entry in manifest["fit"]:
        before[entry["source"]] += sum(r["question_role"] == "train" for r in entry["records"])
        records, rows = clean_training_records(entry["records"])
        entry["records"] = records
        entry["question_uids"] = [record["question_uid"] for record in records]
        entry["entry_sha256"] = contract_hash(
            {key: value for key, value in entry.items() if key != "entry_sha256"}
        )
        after[entry["source"]] += sum(r["question_role"] == "train" for r in records)
        decisions.extend(dict(video=entry["video"], source=entry["source"], **row) for row in rows)
    manifest["manifest_sha256"] = contract_hash(
        {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    )
    schedule = CompleteQASchedule(manifest["fit"], SEED, BATCH_VIDEOS)
    audit = dict(
        source=str(source),
        output=str(output),
        manifest_sha256=manifest["manifest_sha256"],
        before=dict(before),
        after=dict(after),
        decisions=decisions,
        schedule=schedule.describe(schedule.steps * BATCH_VIDEOS),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(manifest, output)
    atomic_json(audit, audit_path)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source", type=Path, required=True, help="the Reader acquisition manifest to clean"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="the cleaned manifest to write (must not exist)"
    )
    parser.add_argument(
        "--audit", type=Path, required=True, help="the audit JSON to write (must not exist)"
    )
    args = parser.parse_args()
    audit = build(args.source, args.out, args.audit)
    print({"before": audit["before"], "after": audit["after"], "schedule": audit["schedule"]})


if __name__ == "__main__":
    main()
