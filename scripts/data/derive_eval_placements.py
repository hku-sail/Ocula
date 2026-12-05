"""Turn a uniform-reset gaze export (scripts/export_gaze.py) into centre-reset placements:
each episode's first observation becomes a centre warp, the other fixations are kept.

    python -m scripts.data.derive_eval_placements --source EXPORT.jsonl --out OUT.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path

from ocula.data.labels import GazeLabel, write_labels
from ocula.rollout import RESET_VERSION

VERSION = "derived_eval_placement_proposal_v1"


def derive_row(row: dict, *, chunk: int = 16) -> dict:
    if not row.get("complete") or not row.get("exact_shared_loop"):
        raise ValueError("proposal derivation requires a complete exact shared-loop export")
    if row.get("observation_unit") != "native_pair" or row.get("chunk") != chunk:
        raise ValueError("proposal observation unit or episode length differs")
    sampling = row["sampling"]
    indices, stamps = sampling["selected_indices"], sampling["selected_pts"]
    if len(indices) != len(stamps) or not indices or len(set(indices)) != len(indices):
        raise ValueError("invalid source clock roster")
    if any(not math.isfinite(stamp) for stamp in stamps) or any(
        after <= before for before, after in pairwise(stamps)
    ):
        raise ValueError("source clock must be finite and strictly increasing")
    if sampling["temporal_protocol_revision"] != "half_open_strict_clock_v2":
        raise ValueError("proposal requires the evaluator's strict source clock")
    observations = indices[::2]
    resets = observations[::chunk]
    if set(row["frames"]) != {str(index) for index in observations}:
        raise ValueError("trajectory is missing or adds an observation label")
    if row.get("uniform_episode_frames") != resets:
        raise ValueError("original trajectory reset roster differs from the source clock")
    frames = {}
    for index in observations:
        label = GazeLabel.from_json(row["frames"][str(index)])
        if index in resets:
            if label.fovea is not False:
                raise ValueError("expected a historical uniform reset")
            frames[str(index)] = dict(g=0.0, x=0.5, y=0.5)
        else:
            if not label.has_gaze or label.fovea is False:
                raise ValueError("a non-reset observation has no explicit fixation")
            frames[str(index)] = dict(row["frames"][str(index)])
    return dict(
        row,
        frames=frames,
        source=VERSION,
        closed_loop=False,
        initial_read="centre_warp",
        reset_version=RESET_VERSION,
        reset_episode_frames=resets,
        uniform_episode_frames=[],
    )


def derive_file(source: Path, output: Path, *, chunk: int = 16) -> dict:
    if output.exists():
        raise FileExistsError(output)
    rows, videos = [], set()
    with source.open() as handle:
        for line in handle:
            row = derive_row(json.loads(line), chunk=chunk)
            video = tuple(row["video"])
            if video in videos:
                raise ValueError(f"duplicate trajectory video: {video}")
            videos.add(video)
            rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_labels(output, rows)
    return dict(
        videos=len(rows),
        observations=sum(len(row["frames"]) for row in rows),
        centre_resets=sum(len(row["reset_episode_frames"]) for row in rows),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="a uniform-reset gaze export (scripts/export_gaze.py)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the centre-reset placements to write (JSONL; must not exist)",
    )
    parser.add_argument("--chunk", type=int, default=16, help="observations per export episode")
    args = parser.parse_args()
    if args.chunk < 2:
        parser.error("--chunk must be at least 2")
    print(json.dumps(derive_file(args.source, args.out, chunk=args.chunk), indent=2))


if __name__ == "__main__":
    main()
