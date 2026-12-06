r"""Audit complete Core8 reports and compare two arms with a paired video bootstrap.

`collect` runs on the host that holds the reports and loads one report at a time. A report must
be complete, without failures, scored on the manifest that is read here, and answer every
question once; its stored prediction must be the option with the highest full-precision
log-probability and its correctness must match the manifest's gold. It writes each arm's 0/1
answers per dataset in sorted-UID order, with the questions' videos and the report headers:

    python -m scripts.tools.core8_report collect --out bits.json \
        --arm uniform=ROOT/{dataset}/pair_0.3s_at_256_16384.json \
        --arm pool2=ROOT/{dataset}/pair_0.3s_at_256_16384__x2.pool2.json

`compare` reports arm A minus arm B in percentage points: per dataset, macro (mean of dataset
accuracies), pooled (question-weighted) and macro without HRVideoBench, with 95% percentile
intervals and whether each excludes zero. The bootstrap follows the suite's statistics: datasets in
name order, source videos (`parent`) resampled within each dataset, both arms on the same draws;
--cluster and --resamples override the suite. Arms collected on different hosts are refused unless
--allow-cross-host is given:

    python -m scripts.tools.core8_report compare bits.json --arms pool2 uniform

`diff` checks that two runs of the same reads agree: reports are paired by file name, and each pair
must answer the same questions with the same predictions, option log-probabilities within --atol
(default 0, bitwise) and the same frames of every video. It prints SAME or DIFF per report and exits
non-zero on any difference:

    python -m scripts.tools.core8_report diff OLD/hrvideobench NEW/hrvideobench
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ocula.data.eval_protocol import CORE8, load_core8, video_parent
from ocula.utils import file_hash

HRVIDEOBENCH = "hrvideobench"
CLUSTERS = ("video", "parent")  # bootstrap units: clips, or the source videos they come from


@dataclass(frozen=True)
class Question:
    """Logical manifest entry for one Core8 multiple-choice question."""

    bench: str
    video: str
    parent: str
    answer: str
    labels: list[str]
    options: list[str]


def manifest_content_digest(questions: dict[str, Question]) -> str:
    """Path-independent digest of logical manifest content (UID, video, ordered options, gold)."""
    payload = [
        [uid, questions[uid].video, questions[uid].options, questions[uid].answer]
        for uid in sorted(questions)
    ]
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def significant_95(ci: Sequence[float]) -> bool:
    """Unrounded two-sided 95% interval significance: strictly above or strictly below zero."""
    return bool(ci[0] > 0.0 or ci[1] < 0.0)


def gold(path: Path | str) -> dict[str, Question]:
    """uid -> Question for every question of a Core8 manifest, rejecting duplicate UIDs."""
    questions: dict[str, Question] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        video = json.loads(line)
        raw_parent = video.get("parent")
        if raw_parent is not None and not isinstance(raw_parent, str):
            raise ValueError(f"{path}: invalid parent for {video.get('video_id')!r}")
        parent = video_parent(video)
        for record in video["records"]:
            uid = record["question_uid"]
            if not isinstance(uid, str) or not uid.strip() or uid in questions:
                raise ValueError(f"{path}: empty or duplicate question UID {uid!r}")
            options = record["options"]
            if not isinstance(options, list) or not all(
                isinstance(o, str) and o.strip() for o in options
            ):
                raise ValueError(f"{path}: invalid MCQ options for {uid!r}")
            labels = [chr(65 + i) for i in range(len(options))]
            if not 2 <= len(options) <= 26 or record["answer"] not in labels:
                raise ValueError(f"{path}: invalid MCQ record {uid!r}")
            questions[uid] = Question(
                bench=video["bench"],
                video=video["video_id"],
                parent=parent,
                answer=record["answer"],
                labels=labels,
                options=options,
            )
    return questions


def audit(path: Path | str, questions: dict[str, Question], manifest_sha256: str):
    """A report's 0/1 answers in sorted-UID order, recomputed from the gold, and its header."""
    report = json.loads(Path(path).read_text())
    if report["complete"] is not True or report["failures"]:
        raise ValueError(f"{path}: the report is incomplete")
    if report["manifest_sha256"] != manifest_sha256:
        raise ValueError(f"{path}: the report was scored on another manifest")
    rows = {str(row["uid"]): row for row in report["scores"]}
    if len(rows) != len(report["scores"]) or rows.keys() != questions.keys():
        raise ValueError(f"{path}: the questions differ from the manifest's")
    bits = []
    for uid in sorted(rows):
        row, question = rows[uid], questions[uid]
        if row.get("bench", question.bench) != question.bench:
            raise ValueError(f"{path}: {uid} benchmark differs from the manifest's")
        if row.get("video") != question.video:
            raise ValueError(f"{path}: {uid} video differs from the manifest's")
        if "parent" in row and row["parent"] is not None and row["parent"] != question.parent:
            raise ValueError(f"{path}: {uid} parent differs from the manifest's")
        if row.get("rotation", 0) != 0:
            raise ValueError(f"{path}: {uid} used nonzero option rotation")
        if "option_labels" in row and list(row["option_labels"]) != question.labels:
            raise ValueError(f"{path}: {uid} option labels differ from the manifest's")
        exact = row["option_logp_exact"]
        if (
            not isinstance(exact, dict)
            or set(exact) != set(question.labels)
            or any(
                not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)
                for v in exact.values()
            )
        ):
            raise ValueError(f"{path}: {uid} has invalid option_logp_exact")
        prediction = max(question.labels, key=exact.__getitem__)
        if row["prediction"] != prediction or row["correct"] != (prediction == question.answer):
            raise ValueError(f"{path}: {uid} differs from the recomputed answer")
        bits.append("1" if prediction == question.answer else "0")
    header = {key: value for key, value in report.items() if key not in ("scores", "summary")}
    return "".join(bits), dict(header, path=str(path))


def collect(args):
    suite = load_core8(args.suite)
    directory = Path(args.manifests or suite["manifests"])
    arms = dict(arm.split("=", 1) for arm in args.arm)
    if len(arms) != len(args.arm):
        raise ValueError("duplicate --arm name")
    datasets = {}
    for name, spec in suite["datasets"].items():
        manifest = directory / spec["manifest"]
        questions = gold(manifest)
        if len(questions) != spec["questions"]:
            raise ValueError(f"{manifest}: {len(questions)} questions, not {spec['questions']}")
        digest = file_hash(manifest)
        uids = sorted(questions)
        result = dict(
            uids=uids,
            videos=[questions[uid].video for uid in uids],
            parents=[questions[uid].parent for uid in uids],
            manifest_content_sha256=manifest_content_digest(questions),
            bits={},
            headers={},
        )
        for arm, pattern in arms.items():
            result["bits"][arm], result["headers"][arm] = audit(
                pattern.format(dataset=name), questions, digest
            )
        datasets[name] = result
        print(
            name, {arm: f"{100 * b.count('1') / len(b):.2f}" for arm, b in result["bits"].items()}
        )
    args.out.write_text(json.dumps(dict(host=args.host, datasets=datasets)) + "\n")


def paired_bootstrap(
    rows: dict[str, tuple[Sequence[str], str, str]], resamples: int, seed: int
) -> dict:
    """A - B from {dataset: (clusters, A answers, B answers)}; see the module docstring."""
    rng = np.random.default_rng(seed)
    names = sorted(rows)
    rest = [name for name in names if name != HRVIDEOBENCH]
    macro, macro_rest, correct = np.zeros((3, 2, resamples))
    total = np.zeros(resamples)
    per_dataset, counts, questions = {}, np.zeros(2, dtype=np.int64), 0
    for name in names:
        clusters, *answers = rows[name]
        scores = np.array([[int(bit) for bit in arm] for arm in answers], dtype=np.float64)
        order = {cluster: i for i, cluster in enumerate(sorted(set(clusters)))}
        index = np.array([order[cluster] for cluster in clusters])
        sizes = np.bincount(index)
        by_cluster = np.stack([np.bincount(index, weights=row) for row in scores])
        drawn, size = np.empty((2, resamples)), np.empty(resamples)
        for first in range(0, resamples, 100):
            draws = rng.integers(0, len(order), size=(min(100, resamples - first), len(order)))
            block = slice(first, first + len(draws))
            size[block] = sizes[draws].sum(1)
            drawn[:, block] = by_cluster[:, draws].sum(-1)
        accuracy = 100 * drawn / size
        macro += accuracy / len(names)
        if name != HRVIDEOBENCH:
            macro_rest += accuracy / len(rest)
        correct += drawn
        total += size
        delta = scores[0] - scores[1]
        ci95 = np.percentile(100 * (drawn[0] - drawn[1]) / size, [2.5, 97.5]).tolist()
        per_dataset[name] = dict(
            accuracy_pp=(100 * scores.mean(1)).tolist(),
            delta_pp=float(100 * delta.mean()),
            ci95_pp=ci95,
            a_only_correct=int((delta == 1).sum()),
            b_only_correct=int((delta == -1).sum()),
            significant_95=significant_95(ci95),
            clusters=len(order),
            questions=len(clusters),
        )
        counts += scores.sum(1).astype(np.int64)
        questions += len(clusters)
    deltas = {name: value["delta_pp"] for name, value in per_dataset.items()}
    macro_ci = np.percentile(macro[0] - macro[1], [2.5, 97.5]).tolist()
    pooled_ci = np.percentile(100 * (correct[0] - correct[1]) / total, [2.5, 97.5]).tolist()
    macro_nohr_delta = float(np.mean([deltas[name] for name in rest])) if rest else None
    macro_nohr_ci = (
        np.percentile(macro_rest[0] - macro_rest[1], [2.5, 97.5]).tolist() if rest else None
    )
    return dict(
        macro_accuracy_pp=np.mean([v["accuracy_pp"] for v in per_dataset.values()], 0).tolist(),
        pooled_accuracy_pp=(100 * counts / questions).tolist(),
        macro_delta_pp=float(np.mean(list(deltas.values()))),
        macro_ci95_pp=macro_ci,
        pooled_delta_pp=100 * int(counts[0] - counts[1]) / questions,
        pooled_ci95_pp=pooled_ci,
        macro_nohr_delta_pp=macro_nohr_delta,
        macro_nohr_ci95_pp=macro_nohr_ci,
        per_dataset=per_dataset,
        macro_significant_95=significant_95(macro_ci),
        pooled_significant_95=significant_95(pooled_ci),
        macro_nohr_significant_95=None if macro_nohr_ci is None else significant_95(macro_nohr_ci),
    )


def _check_bits(bits: object, expected_length: int, dataset: str, arm: str) -> str:
    if not isinstance(bits, str) or len(bits) != expected_length or set(bits) - {"0", "1"}:
        raise ValueError(f"{dataset}: arm {arm!r} has invalid bits")
    return bits


def bootstrap_settings(args: argparse.Namespace) -> tuple[str, int, int]:
    """(cluster, resamples, seed): the suite's statistics, after --cluster and --resamples."""
    statistics = load_core8(args.suite)["statistics"]
    cluster = args.cluster or statistics["cluster"]
    if cluster not in CLUSTERS:
        raise ValueError(f"{args.suite}: cluster must be one of {CLUSTERS}, got {cluster!r}")
    resamples = statistics["resamples"] if args.resamples is None else args.resamples
    if resamples < 1:
        raise ValueError("--resamples must be positive")
    return cluster, resamples, statistics["seed"]


def arm_sources(
    files: Sequence[dict], arms: Sequence[str], *, allow_cross_host: bool
) -> tuple[list[dict], list[str | None]]:
    """(each arm's datasets, each arm's host): an arm must be in exactly one bits file, for every
    dataset of that file; arms collected on different hosts need `allow_cross_host`."""
    sources = []
    for arm in arms:
        owners = [
            f
            for f in files
            if f.get("datasets") and any(arm in ds["bits"] for ds in f["datasets"].values())
        ]
        if len(owners) != 1:
            raise ValueError(f"arm {arm!r} is in {len(owners)} of the bits files")
        if not all(arm in ds["bits"] for ds in owners[0]["datasets"].values()):
            raise ValueError(f"arm {arm!r} is missing from some datasets")
        sources.append(owners[0])
    hosts = [source.get("host") for source in sources]
    if hosts[0] != hosts[1] and not allow_cross_host:
        raise ValueError(f"the arms ran on {hosts[0]} and {hosts[1]}; see --allow-cross-host")
    return [source["datasets"] for source in sources], hosts


def _shared_questions(name: str, left: dict, right: dict) -> tuple[list[str], list[str]]:
    """(videos, parents) of a dataset's questions; both arms must list the same ones in order."""
    uids = left.get("uids")
    if not isinstance(uids, list) or not uids or len(set(uids)) != len(uids):
        raise ValueError(f"{name}: invalid or duplicate UIDs")
    if right.get("uids") != uids:
        raise ValueError(f"{name}: the arms answered different questions")
    videos = left.get("videos")
    if not isinstance(videos, list) or len(videos) != len(uids) or right.get("videos") != videos:
        raise ValueError(f"{name}: the arms disagree on question videos")
    parents, other = left.get("parents"), right.get("parents")
    if (
        not isinstance(parents, list)
        or not isinstance(other, list)
        or len(parents) != len(uids)
        or any(not isinstance(p, str) or not p.strip() for p in parents)
    ):
        raise ValueError(f"{name}: missing parents; re-run collect from the original manifests")
    if other != parents:
        raise ValueError(f"{name}: the arms disagree on source parents")
    return videos, parents


def paired_rows(
    first: dict, second: dict, a: str, b: str, cluster: str
) -> dict[str, tuple[list[str], str, str]]:
    """{dataset: (each question's cluster, A's answers, B's answers)} of two arms that answered
    the same questions of the same manifest content."""
    if not first or set(first) != set(second):
        raise ValueError("the arms cover different datasets")
    rows = {}
    for name in sorted(first):
        left, right = first[name], second[name]
        videos, parents = _shared_questions(name, left, right)
        digests = [side.get("manifest_content_sha256") for side in (left, right)]
        if not all(isinstance(d, str) and re.fullmatch(r"[0-9a-f]{64}", d) for d in digests):
            raise ValueError(
                f"{name}: missing manifest_content_sha256; "
                "re-run collect from the original manifests"
            )
        if digests[0] != digests[1]:
            raise ValueError(f"{name}: manifest content or option order differs between arms")
        bits_a = _check_bits(left["bits"].get(a), len(videos), name, a)
        bits_b = _check_bits(right["bits"].get(b), len(videos), name, b)
        rows[name] = (parents if cluster == "parent" else videos, bits_a, bits_b)
    return rows


def compare(args: argparse.Namespace) -> None:
    """Print arm A minus arm B under the suite's paired bootstrap; see the module docstring."""
    cluster, resamples, seed = bootstrap_settings(args)
    files = [json.loads(path.read_text()) for path in args.bits]
    (first, second), hosts = arm_sources(files, args.arms, allow_cross_host=args.allow_cross_host)
    a, b = args.arms
    result = paired_bootstrap(paired_rows(first, second, a, b, cluster), resamples, seed)
    payload = dict(a=a, b=b, hosts=hosts, cluster=cluster, resamples=resamples, seed=seed, **result)
    print(json.dumps(payload, indent=2))


def answers(path):
    """uid -> (prediction, option_logp_exact) and (bench, video) -> sampling of one report."""
    scores = json.loads(Path(path).read_text())["scores"]
    rows = {str(row["uid"]): (row["prediction"], row["option_logp_exact"]) for row in scores}
    if len(rows) != len(scores):
        raise ValueError(f"{path}: a question is answered twice")
    return rows, {(row["bench"], row["video"]): row["sampling"] for row in scores}


def logp_gap(a, b):
    if a.keys() != b.keys():
        return float("inf")
    return max(abs(a[letter] - b[letter]) for letter in a)


def diff(args):
    names = sorted({path.name for folder in (args.a, args.b) for path in folder.glob("*.json")})
    different = 0
    for name in names:
        if not (args.a / name).exists() or not (args.b / name).exists():
            print(f"{name}: DIFF (only in {'B' if (args.b / name).exists() else 'A'})")
            different += 1
            continue
        (rows, sampling), (other, other_sampling) = answers(args.a / name), answers(args.b / name)
        common = rows.keys() & other.keys()
        gap = max((logp_gap(rows[uid][1], other[uid][1]) for uid in common), default=0.0)
        problems = [
            f"{count} {what}"
            for count, what in (
                (len(rows.keys() ^ other.keys()), "questions in one report only"),
                (sum(rows[uid][0] != other[uid][0] for uid in common), "predictions differ"),
                (
                    sum(
                        sampling.get(video) != other_sampling.get(video)
                        for video in sampling.keys() | other_sampling.keys()
                    ),
                    "videos sampled differently",
                ),
            )
            if count
        ]
        if gap > args.atol:
            problems.append(f"max |d logp| {gap:.3g} > {args.atol:g}")
        different += bool(problems)
        detail = "; ".join(problems) if problems else f"max |d logp| {gap:.3g}"
        print(f"{name}: {'DIFF' if problems else 'SAME'} ({len(common)} questions; {detail})")
    if different:
        raise SystemExit(f"{different} of {len(names)} reports differ")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    gather = commands.add_parser("collect", help="audit complete reports into 0/1 answers")
    gather.add_argument(
        "--host",
        default=platform.node(),
        help="the host that holds the reports (default: this machine's name)",
    )
    gather.add_argument(
        "--arm", action="append", required=True, metavar="NAME=PATH", help="PATH has {dataset}"
    )
    gather.add_argument("--manifests", type=Path, help="this host's Core8 manifest directory")
    gather.add_argument(
        "--out", type=Path, required=True, help="where to write the arms' 0/1 answers (JSON)"
    )
    contrast = commands.add_parser("compare", help="paired bootstrap of arm A minus arm B")
    contrast.add_argument("bits", type=Path, nargs="+", help="files written by collect")
    contrast.add_argument(
        "--arms", nargs=2, required=True, metavar=("A", "B"), help="report arm A minus arm B"
    )
    contrast.add_argument(
        "--allow-cross-host",
        action="store_true",
        help="compare arms collected on different hosts",
    )
    contrast.add_argument(
        "--cluster", choices=CLUSTERS, help="bootstrap cluster unit (default: the suite's)"
    )
    contrast.add_argument(
        "--resamples", type=int, help="number of bootstrap draws (default: the suite's)"
    )
    for command in (gather, contrast):
        command.add_argument("--suite", type=Path, default=CORE8, help="the Core8 suite YAML")
    agree = commands.add_parser("diff", help="report-by-report equality of two runs")
    agree.add_argument("a", type=Path, help="a directory of reports")
    agree.add_argument("b", type=Path, help="the other run's directory")
    agree.add_argument("--atol", type=float, default=0.0, help="largest |d option_logp_exact|")
    args = parser.parse_args(argv)
    dict(collect=collect, compare=compare, diff=diff)[args.command](args)


if __name__ == "__main__":
    main()
