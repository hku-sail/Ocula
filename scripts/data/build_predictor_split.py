r"""Build the Predictor's FIT/DEV split from a labelled acquisition manifest.

Records that share a parent or a media file with a Core8 video are dropped, closed transitively
over both identities. DEV is a frozen roster (`heldout_records` of a JSON file such as a previous
build's dev_roster.json) or a seeded draw of whole parent/media groups from each source; every other
record is FIT. Label and candidate rows are copied unchanged and validated per split.

    python -m scripts.data.build_predictor_split --manifest MANIFEST --labels LABELS \
        --candidates CANDIDATES --label-protocol PROTOCOL --core8 CORE8_MANIFESTS \
        --sources llava_video motionbench_caption nextqa perception_test \
        --dev-per-source 16 --seed 47 --out OUT
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from ocula.data.acquisition import contract_hash, load_acquisition_manifest, resolve_media
from ocula.data.eval_protocol import load_core8
from ocula.data.labels import load_labels
from ocula.data.pairs import validate_pair_timing
from ocula.data.semantic_gaze import validate_semantic_labels
from ocula.training.predictor_eval import EPISODE_FRAMES
from ocula.training.predictor_loss import load_candidates, ranked_candidates
from ocula.utils import atomic_json, stable_key


def stable_seed(seed, *values):
    return int.from_bytes(bytes.fromhex(stable_key(seed, *values))[:8], "little")


def exclusion_entries(path):
    """The parent and media identity of every video in a benchmark JSONL manifest."""
    with Path(path).open() as handle:
        rows = [json.loads(line) for line in handle]
    entries = []
    for row in rows:
        media = row["media"]
        if isinstance(media, str):
            media = dict(video_path=media)
        entries.append(dict(parent=row["parent"], source_contract=dict(media=media)))
    return entries


def media_locator(entry: dict) -> tuple:
    """The manifest's portable file path or TAR byte slice, as stored in a DEV roster."""
    media = entry["source_contract"]["media"]
    if isinstance(media, str):
        return (media,)
    if "media_container" in media:
        return media["media_container"], int(media["media_offset"]), int(media["media_bytes"])
    return (media["video_path"],)


def resolved_locator(locator, media_root):
    path, *member = locator
    if not member and path.startswith("zip:"):
        path, name = path[4:].split("::", 1)
        member = [name]
    resolved = resolve_media(dict(video_path=path), media_root)["video_path"]
    return (str(Path(resolved).resolve()), *member)


def media_key(entry: dict, media_root=None) -> tuple:
    return resolved_locator(media_locator(entry), media_root)


def isolate(entries, core8, media_root=None, core8_media_root=None):
    """Exclude connected parent/media groups across both manifest roots."""
    leaders = {}

    def find(key):
        leaders.setdefault(key, key)
        while leaders[key] != key:
            leaders[key] = leaders[leaders[key]]
            key = leaders[key]
        return key

    for records, root in ((entries, media_root), (core8, core8_media_root or media_root)):
        for record in records:
            parent, media = ("parent", record["parent"]), ("media", media_key(record, root))
            leaders[find(media)] = find(parent)

    def group(record):
        return find(("parent", record["parent"]))

    blocked = {group(e) for e in core8}
    return [e for e in entries if group(e) not in blocked], group


def select_dev(entries, group, sources, per_source, seed):
    """The records of `per_source` seeded groups from each source; a group has one source."""
    members = defaultdict(list)
    for entry in entries:
        members[group(entry)].append(entry)
    ranked = defaultdict(list)
    for records in members.values():
        if len({e["source"] for e in records}) == 1 and records[0]["source"] in sources:
            first = min(records, key=lambda e: stable_seed(seed, e["video"]))
            ranked[first["source"]].append((stable_seed(seed, first["parent"]), records))
    roster = []
    for source in sources:
        if len(ranked[source]) < per_source:
            raise ValueError(f"{source}: {len(ranked[source])} groups for {per_source} requested")
        for _, records in sorted(ranked[source], key=lambda item: item[0])[:per_source]:
            roster.extend(
                dict(video=e["video"], parent=e["parent"], media=media_locator(e)) for e in records
            )
    return roster


def assign(entries, roster, media_root=None):
    """Bind each roster video to its parent and media, then require whole disjoint groups."""
    heldout = {tuple(row["video"]): row for row in roster}
    if len(heldout) != len(roster):
        raise ValueError("duplicate video in the DEV roster")
    fit, dev = [], []
    for entry in entries:
        row = heldout.pop(tuple(entry["video"]), None)
        if row is None:
            fit.append(entry)
        elif entry["parent"] == row["parent"] and media_key(entry, media_root) == resolved_locator(
            row["media"], media_root
        ):
            dev.append(entry)
        else:
            raise ValueError("the DEV roster does not match the manifest outside Core8")
    if heldout:
        raise ValueError("the DEV roster does not match the manifest outside Core8")
    shared_parents = {e["parent"] for e in fit} & {e["parent"] for e in dev}
    shared_media = {media_key(e, media_root) for e in fit} & {media_key(e, media_root) for e in dev}
    if shared_parents or shared_media:
        raise ValueError("the DEV roster does not match whole parent/media groups")
    return dict(fit=fit, dev=dev)


def copy_rows(source, destination, videos):
    with Path(source).open() as rows, destination.open("x") as output:
        for line in rows:
            if tuple(json.loads(line)["video"]) in videos:
                output.write(line if line.endswith("\n") else line + "\n")


def check_candidates(path, labels, entries):
    """Refuse a candidates file unless it holds every entry once, with 1-3 candidates
    (x, y, importance, changing) at exactly the entry's labelled decisions: finite, inside the
    frame, by falling importance, the first at the decision's label."""
    selected = {tuple(e["video"]) for e in entries}
    seen = set()
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            video = tuple(row["video"])
            if video not in selected:
                continue
            if video in seen:
                raise ValueError(f"duplicate candidates: {video}")
            seen.add(video)
            for number, values in row["frames"].items():
                frame = int(number)
                label = labels[video].get(frame)
                if label is None or not label.has_gaze:
                    raise ValueError(f"candidate without a labelled decision: {video} {frame}")
                if not isinstance(values, list) or not 1 <= len(values) <= 3:
                    raise ValueError("ranked decisions require 1..3 candidates")
                previous = math.inf
                for candidate in values:
                    if len(candidate) != 4:
                        raise ValueError("candidate must have x,y,importance,changing")
                    x, y, importance, changing = candidate
                    if not all(math.isfinite(float(v)) for v in candidate):
                        raise ValueError("nonfinite candidate")
                    if not (0 <= x <= 1 and 0 <= y <= 1) or importance > previous:
                        raise ValueError("invalid coordinate or unsorted candidate importance")
                    if changing not in (0, 1):
                        raise ValueError("invalid changing flag")
                    previous = importance
                if abs(values[0][0] - label.x) > 1e-8 or abs(values[0][1] - label.y) > 1e-8:
                    raise ValueError(f"candidate c1 does not equal label: {video} {frame}")
            expected = {n for n, label in labels[video].items() if label.has_gaze}
            if set(map(int, row["frames"])) != expected:
                raise ValueError(f"candidate/label frame mismatch: {video}")
    if seen != selected:
        raise ValueError(f"candidate video roster mismatch: {len(seen)}/{len(selected)}")


def audit(entries, directory, protocol, sources):
    """Validate one split's labels and candidates and summarize its ranked candidate prior."""
    labels = load_labels(directory / "labels.jsonl")
    check_candidates(directory / "candidates.jsonl", labels, entries)
    candidates = load_candidates(directory / "candidates.jsonl", entries)
    alternatives, duplicates, c1_mass, distinct = 0, 0, 0.0, Counter()
    for frames in candidates.values():
        for values in frames.values():
            canonical, weights = ranked_candidates(values)
            alternatives += len(values) - 1
            duplicates += len(values) - len(canonical)
            distinct[len(canonical)] += 1
            c1 = next(i for i, c in enumerate(canonical) if c[:2] == values[0][:2])
            c1_mass += float(weights[c1])
    return dict(
        records=len(entries),
        parents=len({e["parent"] for e in entries}),
        records_by_source=dict(Counter(e["source"] for e in entries)),
        parents_by_source={
            source: len({e["parent"] for e in entries if e["source"] == source})
            for source in sources
        },
        candidates=dict(
            videos=len(candidates),
            decisions=sum(distinct.values()),
            alternative_points=alternatives,
        ),
        exact_duplicate_candidate_points=duplicates,
        distinct_candidates_per_decision=dict(distinct),
        mean_c1_prior_mass=c1_mass / sum(distinct.values()),
        timing=validate_pair_timing(entries, directory / "labels.jsonl", EPISODE_FRAMES),
        semantic=validate_semantic_labels(directory / "labels.jsonl", entries, protocol),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    paths = {
        "manifest": "the acquisition manifest to split",
        "labels": "the teacher labels (JSONL)",
        "candidates": "the ranked teacher candidates (JSONL)",
        "label-protocol": "the labeling protocol JSON, copied to OUT/protocol.json",
        "core8": "the directory of Core8 manifests (NAME.jsonl) to isolate from",
        "out": "the output directory (must not exist)",
    }
    for name, text in paths.items():
        parser.add_argument(f"--{name}", type=Path, required=True, help=text)
    parser.add_argument("--media-root", type=Path, help="base for relative training media paths")
    parser.add_argument(
        "--core8-media-root", type=Path, help="Core8 media base (default: --media-root)"
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        required=True,
        help="the training sources, used for the DEV draw and the per-source summaries",
    )
    roster_source = parser.add_mutually_exclusive_group(required=True)
    roster_source.add_argument(
        "--dev-roster",
        type=Path,
        help="a previous build's dev_roster.json: its heldout_records become DEV",
    )
    roster_source.add_argument(
        "--dev-per-source",
        type=int,
        help="draw DEV as this many seeded parent/media groups per source",
    )
    parser.add_argument(
        "--seed", type=int, default=47, help="the seed of the --dev-per-source draw"
    )
    args = parser.parse_args(argv)

    manifest = load_acquisition_manifest(args.manifest)
    datasets = load_core8()["datasets"]
    core8 = [e for name in datasets for e in exclusion_entries(args.core8 / f"{name}.jsonl")]
    kept, group = isolate(manifest["fit"], core8, args.media_root, args.core8_media_root)
    if args.dev_roster:
        roster = json.loads(args.dev_roster.read_text())["heldout_records"]
        selection = dict(roster=str(args.dev_roster))
    else:
        roster = select_dev(kept, group, args.sources, args.dev_per_source, args.seed)
        selection = dict(per_source=args.dev_per_source, seed=args.seed)
    splits = assign(kept, roster, args.media_root)

    args.out.mkdir(parents=True)
    atomic_json(dict(heldout_records=roster), args.out / "dev_roster.json")
    shutil.copy2(args.label_protocol, args.out / "protocol.json")
    protocol = json.loads(args.label_protocol.read_text())
    inputs = ("manifest", "labels", "candidates", "label_protocol", "core8")
    summary = dict(
        inputs={name: str(getattr(args, name)) for name in inputs},
        core8_excluded_records=len(manifest["fit"]) - len(kept),
        dev_selection=selection,
        splits={},
    )
    for name, entries in splits.items():
        directory = args.out / name
        directory.mkdir()
        body = {key: manifest[key] for key in ("schema", "complete", "config")}
        body.update(splits=dict(fit=entries), fit=entries)
        body["manifest_sha256"] = contract_hash(body)
        atomic_json(body, directory / "manifest.json")
        videos = {tuple(e["video"]) for e in entries}
        copy_rows(args.labels, directory / "labels.jsonl", videos)
        copy_rows(args.candidates, directory / "candidates.jsonl", videos)
        summary["splits"][name] = audit(entries, directory, protocol, args.sources)
    atomic_json(summary, args.out / "summary.json")
    print(json.dumps({name: value["records"] for name, value in summary["splits"].items()}))


if __name__ == "__main__":
    main()
