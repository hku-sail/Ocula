"""Questions and the frozen reader's score of a trajectory's observations."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ocula.data.mcq import mcq_query
from ocula.models.qwen3 import EmbeddedReader, Observation
from ocula.utils import stable_key


def evaluation_questions(records: list[dict], *, seed: int, video: tuple) -> list[tuple[int, int]]:
    """Every distinct multiple-choice question of the records, in a fixed seed-keyed order: its
    first record's index and one rotation."""
    first = {}
    for index, record in enumerate(records):
        if record.get("task_type", "mcq") == "mcq":
            first.setdefault(record["question_uid"], index)
    chosen = sorted(first, key=lambda uid: stable_key(seed, video, uid, "eval-question"))
    return [
        (
            first[uid],
            int(stable_key(seed, uid, "eval-rotation")[:8], 16)
            % len(records[first[uid]]["options"]),
        )
        for uid in chosen
    ]


@torch.no_grad()
def score_questions(
    reader: EmbeddedReader,
    observations: list[Observation],
    stamps: list[float],
    records: list[dict],
    plan: list[tuple[int, int]],
) -> list[dict]:
    """Per planned multiple-choice question: the correct letter's log-probability, whether the
    argmax is correct, and every rotated option's log-probability (for paired and per-option
    analyses). The reader reads the observations once and answers every question from it."""
    queries, targets = [], []
    for index, rotation in plan:
        prompt, answer_ids, target = mcq_query(records[index], rotation, reader.tokenizer)
        queries.append((prompt, answer_ids))
        targets.append(target)
    outputs = reader.answer(observations, stamps, queries)
    scores = []
    for (index, rotation), target, output in zip(plan, targets, outputs, strict=True):
        logits = output.float()
        logp = F.log_softmax(logits, dim=-1)
        scores.append(
            dict(
                uid=records[index]["question_uid"],
                rotation=rotation,
                logp=float(logp[target]),
                correct=float(int(logits.argmax()) == target),
                option_logp=[round(v, 6) for v in logp.tolist()],
            )
        )
    return scores
