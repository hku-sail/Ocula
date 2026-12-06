"""A benchmark's annotations as a JSONL manifest for scripts/evaluate.py: one
line per video with its media path and multiple-choice records in the official option order.

    python -m scripts.data.build_manifest --bench videomme --out OUT.jsonl
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import re
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

DATA = Path("datasets")


def lettered(options: list) -> list[str]:
    """Options as `A. text`, in the given order; a present letter prefix must match its place."""
    out = []
    for index, option in enumerate(options):
        text = str(option).strip()
        prefix = re.match(r"^([A-Z])[.)]\s+", text)
        if prefix:
            if prefix[1] != chr(65 + index):
                raise ValueError(f"option {index} has prefix {prefix[1]}: {text!r}")
            text = text[prefix.end() :]
        if not text:
            raise ValueError("empty option text")
        out.append(f"{chr(65 + index)}. {text}")
    return out


def record(uid: str, question: str, options: list, answer: str, **meta) -> dict:
    options = lettered(options)
    if answer not in [chr(65 + i) for i in range(len(options))]:
        raise ValueError(f"{uid}: answer {answer!r} is not an option letter")
    return dict(
        question_uid=uid,
        question=str(question).strip(),
        options=options,
        answer=answer,
        task_type="mcq",
        meta=meta,
    )


def add(
    videos: dict, bench: str, video_id: str, media: Path, row: dict, *, parent: str | None = None
) -> None:
    parent = parent or f"{bench}:{video_id}"
    entry = videos.setdefault(
        video_id,
        dict(
            bench=bench,
            video_id=video_id,
            media=str(media),
            parent=parent,
            records=[],
        ),
    )
    if entry["parent"] != parent:
        raise ValueError(f"conflicting source parents for {bench}:{video_id}")
    entry["records"].append(row)


def videomme(root: Path) -> list[dict]:
    import pandas as pd

    table = pd.read_parquet(root / "annotations/videomme/test-00000-of-00001.parquet")
    videos: dict = {}
    for row in table.itertuples():
        add(
            videos,
            "videomme",
            row.videoID,
            root / "media/data" / f"{row.videoID}.mp4",
            record(
                f"videomme:{row.question_id}",
                row.question,
                list(row.options),
                row.answer,
                duration=row.duration,
                domain=row.domain,
                category=row.task_type,
            ),
        )
    return list(videos.values())


def hrvideobench(root: Path) -> list[dict]:
    videos: dict = {}
    for line in (root / "hrvideobench.jsonl").read_text().splitlines():
        row = json.loads(line)
        video_id = Path(row["video_path"]).stem
        answer = row["mcq"]["correct_option"].split(".", 1)[0].strip()
        add(
            videos,
            "hrvideobench",
            video_id,
            root / row["video_path"],
            record(
                f"hrvideobench:{video_id}:{len(videos.get(video_id, {}).get('records', []))}",
                row["qa"]["question"],
                row["mcq"]["options"],
                answer,
                category=row["category"],
                qa_type=row["qa_type"],
            ),
        )
    return list(videos.values())


def nextqa_test(root: Path) -> list[dict]:
    paths = {
        (r := json.loads(line))["id"]: r["path"]
        for line in (root / "video_index.jsonl").read_text().splitlines()
    }
    videos: dict = {}
    with (root / "annotations/test.csv").open() as handle:
        for row in csv.DictReader(handle):
            add(
                videos,
                "nextqa",
                row["video"],
                Path(paths[row["video"]]),
                record(
                    f"nextqa:{row['video']}:{row['qid']}",
                    row["question"],
                    [row[f"a{i}"] for i in range(5)],
                    chr(65 + int(row["answer"])),
                    category=row["type"],
                ),
            )
    return list(videos.values())


DETAIL_LETTERS = "ABCDEFGH"


def tomato_parent(row: dict) -> str:
    """Group edits by their source recording, falling back to the demonstration key."""
    url = str(row.get("video_source_url") or "").strip()
    source = urlsplit(url)
    if source.hostname in {"youtube.com", "www.youtube.com"} and source.path == "/watch":
        video = parse_qs(source.query).get("v")
        if video:
            return f"youtube:{video[0]}"
    if source.scheme in {"http", "https"} and source.path.lower().endswith(".mp4"):
        return "source_url_sha256:" + hashlib.sha256(url.encode()).hexdigest()
    return f"tomato:{row['demonstration_type']}/{row['key'].split('-')[0]}"


def tomato(root: Path) -> list[dict]:
    """TOMATO: one video per demonstration clip, its questions with lettered options."""
    import pandas as pd

    base = root / "TOMATO"
    frames = [
        pd.read_parquet(f) for f in sorted(glob.glob(str(base / "annotations/data/*.parquet")))
    ]
    videos: dict = {}
    for i, row in enumerate(pd.concat(frames).to_dict("records")):
        name = f"{row['demonstration_type']}/{row['key']}"
        options = [f"{DETAIL_LETTERS[k]}. {str(o).strip()}" for k, o in enumerate(row["options"])]
        add(
            videos,
            "tomato",
            name,
            base / "media/videos" / f"{name}.mp4",
            record(
                f"tomato:{name}:{i}",
                row["question"],
                options,
                DETAIL_LETTERS[int(row["answer"])],
                category=row["motion_type"],
            ),
            parent=tomato_parent(row),
        )
    return list(videos.values())


def motionbench(root: Path) -> list[dict]:
    """MotionBench dev: the multiple-choice questions whose media are local."""
    base = root / "MotionBench"
    media = base / "media/MotionBench"
    videos: dict = {}
    for line in (base / "annotations/video_info.meta.jsonl").read_text().splitlines():
        row = json.loads(line)
        qa = row["qa"][0]
        if qa["answer"] not in DETAIL_LETTERS:
            continue
        lines = [x.strip() for x in qa["question"].split("\n") if x.strip()]
        options = [x for x in lines if re.match(r"^[A-Z]\.\s", x)]
        if len(options) < 2:
            continue
        path = next(
            (
                media / d / row["video_path"]
                for d in ("self-collected", "public-dataset")
                if (media / d / row["video_path"]).exists()
            ),
            None,
        )
        if path is None:
            continue
        add(
            videos,
            "motionbench",
            row["video_path"],
            path,
            record(
                f"motionbench:{qa['uid']}",
                " ".join(x for x in lines if x not in options),
                options,
                qa["answer"],
                category=row["question_type"],
            ),
            parent=f"motionbench:{row['key']}",
        )
    return list(videos.values())


def perception_valid(root: Path) -> list[dict]:
    """Perception Test valid MC; media are `zip:ARCHIVE::MEMBER`
    (scripts/evaluate.py extracts them)."""
    from ocula.data import source_cutoff

    mapping_bytes = (root / "valid/cut_frame_mapping_valid.json").read_bytes()
    mapping = json.loads(mapping_bytes)
    mapping_sha256 = hashlib.sha256(mapping_bytes).hexdigest()
    with zipfile.ZipFile(root / "valid/mc_question_valid_annotations.zip") as archive:
        table = json.loads(archive.read("mc_question_valid.json"))
    videos: dict = {}
    for video_id, item in table.items():
        for q in item["mc_question"]:
            add(
                videos,
                "perception_test",
                video_id,
                f"zip:{root / 'valid/valid_videos.zip'}::videos/{video_id}.mp4",
                record(
                    f"perception_test:{video_id}:{q['id']}",
                    q["question"],
                    q["options"],
                    chr(65 + int(q["answer_id"])),
                    area=q["area"],
                    category=q["reasoning"],
                ),
            )
    for video_id, video in videos.items():
        if video_id not in mapping:
            raise ValueError(f"missing Perception Test frame cut for {video_id}")
        cut = dict(
            schema=source_cutoff.CUT_SCHEMA,
            index_basis=source_cutoff.INDEX_BASIS,
            convention=source_cutoff.CONVENTION,
            stop_exclusive=mapping[video_id],
            mapping_sha256=mapping_sha256,
            video_id=video_id,
        )
        source_cutoff.validate_frame_cut(cut)
        video["frame_cut"] = cut
    return list(videos.values())


OPTION = re.compile(r"^\(?([A-Z])[.)]\s*")  # an option line: `A. x` or `(A) x`


def split_options(text: str) -> tuple[str, list[str]]:
    """(question, options) of a question whose options are lines `A. x` or `(A) x`."""
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    options = [x for x in lines if OPTION.match(x)]
    question = " ".join(x for x in lines if x not in options)
    return question, [OPTION.sub("", x) for x in options]


def mme_videoocr_mc(root: Path) -> list[dict]:
    """MME-VideoOCR, its multiple-choice questions only (1,456 of 2,000)."""
    videos: dict = {}
    for row in json.loads((root / "annotations/dataset.json").read_text()):
        if row["eval_method"] != "multiple_choice":
            continue
        add(
            videos,
            "mme_videoocr",
            str(row["video_index"]),
            root / "media/Video" / f"{row['video_index']}.mp4",
            record(
                f"mme_videoocr:{row['index']}",
                row["question"],
                list(row["option"]),
                row["answer"],
                category=row["task_type"],
                task=row["task"],
            ),
        )
    return list(videos.values())


def tempcompass_mc(root: Path) -> list[dict]:
    import pandas as pd

    table = pd.read_parquet(root / "multi-choice/test-00000-of-00001.parquet")
    videos: dict = {}
    counts: dict = {}
    for row in table.itertuples():
        question, options = split_options(row.question)
        k = counts[row.video_id] = counts.get(row.video_id, -1) + 1
        add(
            videos,
            "tempcompass",
            row.video_id,
            root / "videos" / f"{row.video_id}.mp4",
            record(
                f"tempcompass:{row.video_id}:{row.dim}:{k}",
                question,
                options,
                row.answer.split(".")[0].strip(),
                category=row.dim,
            ),
            parent=f"tempcompass:{row.video_id.removesuffix('_reverse')}",
        )
    return list(videos.values())


BUILDERS = {
    "videomme": videomme,
    "hrvideobench": hrvideobench,
    "nextqa_test": nextqa_test,
    "tomato": tomato,
    "motionbench": motionbench,
    "perception_valid": perception_valid,
    "mme_videoocr": mme_videoocr_mc,
    "tempcompass": tempcompass_mc,
}
ROOTS = {
    "videomme": DATA / "Video-MME",
    "hrvideobench": DATA / "HRVideoBench",
    "nextqa_test": DATA / "NExT-QA",
    "tomato": DATA,
    "motionbench": DATA,
    "perception_valid": DATA / "Perception-Test",
    "mme_videoocr": DATA / "MME-VideoOCR",
    "tempcompass": DATA / "TempCompass",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--bench",
        choices=sorted(BUILDERS),
        required=True,
        help="the benchmark whose annotations to convert",
    )
    parser.add_argument("--root", type=Path, help="instead of the default dataset root")
    parser.add_argument("--out", type=Path, required=True, help="the JSONL manifest to write")
    args = parser.parse_args()
    videos = BUILDERS[args.bench](args.root or ROOTS[args.bench])
    missing = [
        v["media"]
        for v in videos
        if not v["media"].startswith("zip:") and not Path(v["media"]).is_file()
    ]
    if any(v["media"].startswith("zip:") for v in videos):
        archives: dict = {}
        for v in videos:
            if v["media"].startswith("zip:"):
                archive, member = v["media"][4:].split("::")
                if archive not in archives:
                    archives[archive] = set(zipfile.ZipFile(archive).namelist())
                if member not in archives[archive]:
                    missing.append(v["media"])
    if missing:
        raise SystemExit(f"{len(missing)} media files missing, e.g. {missing[0]}")
    uids = [r["question_uid"] for v in videos for r in v["records"]]
    if len(uids) != len(set(uids)):
        raise SystemExit("duplicate question uids")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(v) + "\n" for v in videos))
    print(f"{args.bench}: {len(videos)} videos, {len(uids)} questions -> {args.out}")


if __name__ == "__main__":
    main()
