"""Control label sets from a uniform-reset gaze export (scripts/export_gaze.py), on exactly
its frames:

centre   every labelled fovea at (0.5, 0.5);
static   every labelled fovea at the benchmark's mean fixation (a static prior);
shuffle  each video takes another video's fixations of the same benchmark (a seeded
         derangement), matched by order among foveated observations; each target keeps its own uniform resets;
random   each episode keeps its uniform first read, and every later observation gets the point
         that the evaluator's `seededrandom:SEED` control draws for that video, episode start
         and frame (a closed-loop `--predictor NAME=seededrandom:SEED` read uses the
         evaluation's own frames and episode resets instead).

python -m scripts.data.control_placements --placements gaze.jsonl --mode shuffle --seed 47 --out shuffle.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ocula.data.eval_protocol import seeded_random_gaze
from ocula.data.labels import write_labels

SOURCE = "seededrandom_on_exported_observation_roster_v1"
METADATA = (
    "video",
    "parent",
    "sampling",
    "reader_frames",
    "source_frames",
    "observation_unit",
    "odd_tail_repeated",
    "uniform_episode_frames",
    "chunk",
    "reader_frames_spec",
    "manifest_sha256",
    "shared_input_short_side",
)


def ordered(row: dict) -> list[tuple[int, dict]]:
    return sorted(((int(k), v) for k, v in row["frames"].items()), key=lambda kv: kv[0])


def random_row(row: dict, seed: int) -> dict:
    """The export row's frames with random placements; uniform episode starts are kept."""
    if not (row.get("complete") and row.get("exact_shared_loop")):
        raise ValueError("random placements need a complete exact shared-loop export")
    frames = sorted(int(frame) for frame in row["frames"])
    starts = set(row["uniform_episode_frames"])
    if not frames or frames[0] not in starts:
        raise ValueError("random placements need an export with uniform episode resets")
    placements, start = {}, None
    for frame in frames:
        if frame in starts:
            start = frame
            placements[str(frame)] = dict(g=1.0)
        else:
            x, y = seeded_random_gaze(seed, tuple(row["video"]), start, frame)
            placements[str(frame)] = dict(g=0.0, x=x, y=y)
    return dict(
        {name: row[name] for name in METADATA if name in row},
        frames=placements,
        complete=True,
        exact_shared_loop=True,
        source=SOURCE,
        seed=seed,
    )


def transform(rows: list[dict], mode: str, seed: int) -> list[dict]:
    if mode == "random":
        return [random_row(row, seed) for row in rows]
    by_bench: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("initial_read", "uniform") != "uniform":
            raise ValueError("control placements require an export with uniform episode resets")
        by_bench[row["video"][0]].append(row)
    out = []
    for bench, group in sorted(by_bench.items()):
        point = (0.5, 0.5)
        if mode == "static":
            fovea = [f for r in group for _, f in ordered(r) if f.get("g") == 0.0]
            if fovea:
                point = (
                    sum(f["x"] for f in fovea) / len(fovea),
                    sum(f["y"] for f in fovea) / len(fovea),
                )
        elif mode == "shuffle":
            # A clip containing only episode resets has no fixation to donate.
            eligible = (r for r in group if any(f.get("g") == 0.0 for f in r["frames"].values()))
            order = sorted(eligible, key=lambda r: r["video"][1])
            random.Random(f"{seed}:{bench}").shuffle(order)
            donors = {}
            if len(order) > 1:
                donors = {id(r): order[(i + 1) % len(order)] for i, r in enumerate(order)}
        for row in group:
            frames = {str(number): dict(label) for number, label in ordered(row)}
            foveated = [key for key, label in frames.items() if label.get("g") == 0.0]
            result = dict(row, source=f"public_control_{mode}_v1")
            if mode == "shuffle":
                donor = donors.get(id(row))
                result["donor"] = donor["video"] if donor else None
                if donor:
                    source = [f for _, f in ordered(donor) if f.get("g") == 0.0]
                    for k, key in enumerate(foveated):
                        pick = round(k * (len(source) - 1) / max(1, len(foveated) - 1))
                        frames[key] = dict(source[pick])
                elif foveated:
                    frames = {}  # No other video has a fixation. Replay the whole frame.
            else:
                for key in foveated:
                    frames[key] = dict(g=0.0, x=point[0], y=point[1])
            result["frames"] = frames
            out.append(result)
    return out


def main(argv=None) -> None:
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cli.add_argument(
        "--placements",
        type=Path,
        required=True,
        help="a uniform-reset gaze export (scripts/export_gaze.py)",
    )
    cli.add_argument(
        "--mode",
        choices=("centre", "static", "shuffle", "random"),
        required=True,
        help="the control to build (see above)",
    )
    cli.add_argument(
        "--seed", type=int, default=47, help="the seed of the shuffle and random controls"
    )
    cli.add_argument(
        "--out", type=Path, required=True, help="the control label set to write (JSONL)"
    )
    args = cli.parse_args(argv)
    rows = [json.loads(line) for line in args.placements.read_text().splitlines() if line.strip()]
    out = transform(rows, args.mode, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_labels(args.out, out)
    print(f"{args.mode}: {len(out)} videos -> {args.out}")


if __name__ == "__main__":
    main()
