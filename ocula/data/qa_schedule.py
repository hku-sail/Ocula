"""Complete QA passes with shared-video groups and crossed warp strengths."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from ocula.data.acquisition import contract_hash
from ocula.data.samplers import SampleDraw

VERSION = "complete_qa_alpha_crossover_v1"


def _seed(*parts: object) -> int:
    return int(contract_hash(parts)[:15], 16)


def option_text(text: str) -> str:
    """Ignore positional labels and whitespace, preserving meaningful letter case."""
    return " ".join(re.sub(r"^[A-Z][.)]\s*", "", text).split())


def clean_training_records(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Remove only unambiguous exact redundancy and ambiguous correct options.

    Evidence, windows, source fields, and every other metadata value participate
    in duplicate identity. Records outside the train role are left untouched.
    """
    by_content = defaultdict(list)
    decisions = []
    removed = set()
    by_uid = {}
    for record in records:
        if record["question_role"] != "train":
            continue
        uid = record["question_uid"]
        if uid in by_uid:
            if record != by_uid[uid]:
                raise ValueError(f"conflicting records for training UID {uid}")
            continue
        by_uid[uid] = record
        options = [option_text(text) for text in record["options"]]
        answer = ord(record["answer"]) - ord("A")
        if not 0 <= answer < len(options):
            raise ValueError(f"answer outside option range: {uid}")
        correct = options[answer]
        if options.count(correct) > 1:
            removed.add(uid)
            decisions.append(dict(uid=uid, reason="duplicate_correct_option", action="remove"))
        elif len(set(options)) != len(options):
            decisions.append(dict(uid=uid, reason="duplicate_distractor_options", action="retain"))
        metadata = {
            k: v
            for k, v in record.items()
            if k not in ("question_uid", "question", "options", "answer")
        }
        identity = contract_hash(
            [" ".join(record["question"].split()), sorted(options), correct, metadata]
        )
        by_content[identity].append(uid)
    for uids in by_content.values():
        keeper = min(uids)
        for uid in sorted(set(uids) - {keeper}):
            removed.add(uid)
            decisions.append(
                dict(
                    uid=uid,
                    keeper_uid=keeper,
                    reason="identical_question_options_answer_metadata",
                    action="remove",
                )
            )
    seen = set()
    cleaned = []
    for record in records:
        uid = record["question_uid"]
        if record["question_role"] == "train":
            if uid in removed or uid in seen:
                continue
            seen.add(uid)
        cleaned.append(record)
    if not seen:
        raise ValueError("cleaning removed every training question from a video")
    return cleaned, decisions


@dataclass(frozen=True)
class QuestionGroup:
    video: tuple
    parent: str
    source: str
    uid: str
    questions: tuple[tuple[str, int], ...]  # UID, number of options
    alpha_index: int = 0


class CompleteQASchedule:
    """Two finite passes; each QA sees each alpha exactly once.

    Global positions fully determine group membership, order, option rotation,
    and warp strength. Padding has no video and never replays a real question.
    """

    def __init__(
        self,
        entries: list[dict],
        seed: int,
        batch_size: int,
        *,
        questions: int = 4,
        alphas: tuple[float, float] = (0.43, 0.60),
        steps: int = 0,
    ) -> None:
        self.seed, self.batch_size, self.alphas = seed, batch_size, tuple(alphas)
        groups = []
        self.qa_counts = Counter()
        self.video_counts = Counter()
        for entry in entries:
            video = tuple(entry["video"])
            unique = {
                record["question_uid"]: len(record["options"])
                for record in entry["records"]
                if record["question_role"] == "train"
            }
            ordered = sorted(unique, key=lambda uid: (_seed(seed, video, uid, "order"), uid))
            self.qa_counts[entry["source"]] += len(ordered)
            self.video_counts[entry["source"]] += 1
            for start in range(0, len(ordered), questions):
                chunk = ordered[start : start + questions]
                groups.append(
                    QuestionGroup(
                        video,
                        entry["parent"],
                        entry["source"],
                        contract_hash([video, chunk]),
                        tuple((uid, unique[uid]) for uid in chunk),
                    )
                )
        self.groups_per_epoch = len(groups)
        self.padding_per_epoch = -len(groups) % batch_size
        self.epoch_slots = len(groups) + self.padding_per_epoch
        self.steps = 2 * self.epoch_slots // batch_size
        if steps not in (0, self.steps):
            raise ValueError(f"complete QA schedule requires {self.steps} updates, got {steps}")
        self.mean_group_size = sum(self.qa_counts.values()) / len(groups)
        self.padding_scale = self.epoch_slots / len(groups)
        self.source_mass = {s: n / len(entries) for s, n in self.video_counts.items()}
        self.question_weights = {
            s: self.source_mass[s] * sum(self.qa_counts.values()) / n
            for s, n in self.qa_counts.items()
        }
        strata = defaultdict(list)
        for group in groups:
            strata[group.source, len(group.questions)].append(group.uid)
        indices = {}
        for ids in strata.values():
            ids.sort(key=lambda uid: (_seed(seed, uid, "alpha-source-size-stratum"), uid))
            indices.update((uid, ordinal % 2) for ordinal, uid in enumerate(ids))
        self._groups = tuple(
            QuestionGroup(g.video, g.parent, g.source, g.uid, g.questions, indices[g.uid])
            for g in groups
        )
        slots = []
        self._draws = []
        video_visits = Counter()
        for epoch in range(2):
            ordered_groups = sorted(
                self._groups, key=lambda g: (_seed(seed, epoch, g.uid, "group-order"), g.uid)
            )
            for group in ordered_groups:
                slots.append((epoch, group))
                self._draws.append(
                    SampleDraw(group.video, group.parent, group.source, video_visits[group.video])
                )
                video_visits[group.video] += 1
            slots.extend((epoch, None) for _ in range(self.padding_per_epoch))
            self._draws.extend(None for _ in range(self.padding_per_epoch))
        self._slots = tuple(slots)

    def draw(self, position: int) -> SampleDraw | None:
        return self._draws[position]

    def alpha(self, position: int) -> float | None:
        epoch, group = self._slots[position]
        return None if group is None else self.alphas[group.alpha_index ^ epoch]

    def question_plan(self, position: int, records: list[dict]) -> list[tuple[int, int]]:
        epoch, group = self._slots[position]
        if group is None:
            return []
        index = {
            r["question_uid"]: i for i, r in enumerate(records) if r["question_role"] == "train"
        }
        return [
            (index[uid], (_seed(self.seed, group.video, uid, "rotation") + epoch) % count)
            for uid, count in group.questions
        ]

    def backward_scale(self, accumulation: int) -> float:
        """Multiply each weighted QA loss before averaging gradients across ranks."""
        return self.padding_scale / (self.mean_group_size * accumulation)

    def describe(self, processed: int) -> dict:
        prefix = [g for _, g in self._slots[:processed] if g is not None]
        return dict(
            kind=VERSION,
            processed=processed,
            steps=self.steps,
            epochs=2,
            groups_per_epoch=self.groups_per_epoch,
            padding_per_epoch=self.padding_per_epoch,
            mean_group_size=self.mean_group_size,
            padding_scale=self.padding_scale,
            alphas=list(self.alphas),
            source_mass=self.source_mass,
            question_weights=self.question_weights,
            qa_counts=dict(self.qa_counts),
            completed_real_groups=len(prefix),
            completed_qa=sum(len(g.questions) for g in prefix),
            completed_padding=processed - len(prefix),
            schedule_sha256=contract_hash(
                [(epoch, None if g is None else g.uid) for epoch, g in self._slots]
            ),
        )
