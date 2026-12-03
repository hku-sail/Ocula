"""The Reader's complete-QA schedule and record cleaning (ocula.data.qa_schedule)."""

from collections import Counter, defaultdict
from copy import deepcopy

import pytest
import torch

from ocula.data.qa_schedule import CompleteQASchedule, clean_training_records


def question(uid):
    return dict(
        question_uid=uid,
        question_role="train",
        question="What is A?",
        options=["A. red", "B. blue", "C. green"],
        answer="A",
    )


def entries():
    return [
        dict(
            video=[source, str(video)],
            parent=f"{source}:{video}",
            source=source,
            records=[question(f"{source}:{video}:{i}") for i in range(count)],
        )
        for source, video, count in (("a", 0, 5), ("a", 1, 3), ("b", 0, 2))
    ]


def test_each_question_sees_both_strengths_once_and_resume_is_stateless():
    rows = entries()
    schedule = CompleteQASchedule(rows, 47, 3)
    reordered = deepcopy(list(reversed(rows)))
    for entry in reordered:
        entry["records"].reverse()
    resumed = CompleteQASchedule(reordered, 47, 3)
    assert schedule.steps == 4 and schedule.padding_per_epoch == 2
    by_video = {tuple(e["video"]): e for e in rows}
    appearances = defaultdict(list)
    for position in reversed(range(schedule.steps * 3)):
        draw = schedule.draw(position)
        assert draw == resumed.draw(position)
        assert schedule.alpha(position) == resumed.alpha(position)
        if draw is None:
            assert schedule.question_plan(position, []) == []
            continue
        records = by_video[draw.video]["records"]
        plan = schedule.question_plan(position, records)
        reverse_records = list(reversed(records))
        other = resumed.question_plan(position, reverse_records)
        actual = [(records[i]["question_uid"], r) for i, r in plan]
        assert actual == [(reverse_records[i]["question_uid"], r) for i, r in other]
        for uid, rotation in actual:
            appearances[uid].append((schedule.alpha(position), rotation))
    assert len(appearances) == 10
    for seen in appearances.values():
        assert {a for a, _ in seen} == {0.43, 0.60}
        assert len({r for _, r in seen}) == 2
    assert schedule.describe(12)["completed_padding"] == 4
    with pytest.raises(ValueError, match="requires 4"):
        CompleteQASchedule(rows, 47, 3, steps=5)


@pytest.mark.parametrize("world", [1, 2, 4])
def test_group_gradient_with_partial_groups_and_padding_matches_question_objective(world):
    rows = entries()
    schedule = CompleteQASchedule(rows, 47, 4)
    by_video = {tuple(e["video"]): e for e in rows}
    param = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    gradient_sum = torch.zeros_like(param)
    for step in range(schedule.steps):
        rank_grads = []
        for rank in range(world):
            total = param * 0
            for local in range(4 // world):
                position = step * 4 + local * world + rank
                draw = schedule.draw(position)
                if draw is None:
                    continue
                records = by_video[draw.video]["records"]
                for index, _ in schedule.question_plan(position, records):
                    target = float(index + 1) + schedule.alpha(position)
                    total += (
                        schedule.question_weights[draw.domain]
                        * (param - target) ** 2
                        * schedule.backward_scale(4 // world)
                    )
            rank_grads.append(torch.autograd.grad(total, param)[0])
        gradient_sum += torch.stack(rank_grads).mean() / schedule.steps
    reference = param * 0
    for entry in rows:
        source = entry["source"]
        for index, _ in enumerate(entry["records"]):
            for alpha in schedule.alphas:
                reference += (
                    schedule.source_mass[source]
                    / (2 * schedule.qa_counts[source])
                    * (param - (index + 1 + alpha)) ** 2
                )
    torch.testing.assert_close(gradient_sum, torch.autograd.grad(reference, param)[0])


def test_cleaning_preserves_case_metadata_distractors_and_dev_records():
    base = question("a")
    duplicate = dict(base, question_uid="z", options=["A. blue", "B. red", "C. green"], answer="B")
    evidence = dict(base, question_uid="e", evidence=[2])
    case = dict(base, question_uid="case", question="What is a?")
    ambiguous = dict(base, question_uid="bad", options=["A. red", "B. red", "C. green"])
    distractors = dict(base, question_uid="distractors", options=["A. red", "B. green", "C. green"])
    dev = dict(ambiguous, question_uid="dev", question_role="dev")
    cleaned, decisions = clean_training_records(
        [duplicate, base, evidence, case, ambiguous, distractors, dev]
    )
    assert {r["question_uid"] for r in cleaned} == {"a", "e", "case", "distractors", "dev"}
    assert Counter(d["action"] for d in decisions) == {"remove": 2, "retain": 1}
