r"""Turn a uniform-reset Reader placement ledger into the centre-reset ledger the Reader trains on:
each episode's first read becomes a centre warp, every other fixation is kept.

    python -m scripts.data.derive_warp_placements --source LEDGER --manifest MANIFEST \
        [--split fit] --out OUT
"""

import argparse
import json
from pathlib import Path

from ocula.data.acquisition import load_acquisition_manifest
from ocula.data.labels import GazeLabel, write_labels
from ocula.data.pairs import pair_contract


def derive_row(row: dict, entry: dict) -> dict:
    """`row` with a centre warp at each episode's first read; its clock must be `entry`'s."""
    chunk = row["trajectory_contract"]["chunk"]
    if type(chunk) is not int or chunk < 1:
        raise ValueError("placement chunk must be a positive integer")
    expected = pair_contract(entry, chunk)
    if row["trajectory_contract"] != expected:
        raise ValueError(f"placement source clock changed: {entry['video']}")
    numbers = expected["reader_frame_numbers"]
    if set(map(int, row["frames"])) != set(numbers):
        raise ValueError(f"placement source frame coverage differs: {entry['video']}")
    frames = {}
    for index, number in enumerate(numbers):
        original = row["frames"][str(number)]
        label = GazeLabel.from_json(original)
        if index % chunk == 0:
            if label.fovea is not False:
                raise ValueError("a uniform-reset ledger's reset must be explicitly uniform")
            frames[str(number)] = dict(x=0.5, y=0.5, g=0.0)
        else:
            if label.fovea is not True or not label.has_gaze:
                raise ValueError("a uniform-reset ledger's other reads must have an explicit gaze")
            frames[str(number)] = dict(original)
    return dict(row, frames=frames)


def build(source: Path, manifest_path: Path, split: str, output: Path) -> dict:
    """Derive every row of `source`, which must cover the manifest split's videos once each, into
    `output`; the counts of videos, reads and centre-warp resets."""
    if output.exists():
        raise FileExistsError("the derived placement path must be new")
    manifest = load_acquisition_manifest(manifest_path)
    entries = {tuple(e["video"]): e for e in manifest[split]}
    rows, seen = [], set()
    resets = reads = 0
    with source.open() as incoming:
        for line in incoming:
            row = json.loads(line)
            key = tuple(row["video"])
            if key not in entries or key in seen:
                raise ValueError(f"unexpected or duplicate placement video: {key}")
            seen.add(key)
            rows.append(derive_row(row, entries[key]))
            count, chunk = len(row["frames"]), row["trajectory_contract"]["chunk"]
            reads += count
            resets += (count + chunk - 1) // chunk
    if seen != set(entries):
        raise ValueError(f"placement ledger misses {len(set(entries) - seen)} manifest videos")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_labels(output, rows)
    return dict(videos=len(rows), reads=reads, centre_warp_resets=resets)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="the uniform-reset Reader placement ledger (JSONL)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="the Reader acquisition manifest the ledger was built on",
    )
    parser.add_argument(
        "--split", default="fit", help="the manifest split whose videos the ledger covers"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the centre-reset ledger to write (must not exist)",
    )
    args = parser.parse_args()
    print(build(args.source, args.manifest, args.split, args.out))


if __name__ == "__main__":
    main()
