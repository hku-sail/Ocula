"""Questions of a clip and the frozen Reader's score of them (ocula.training.qa)."""

import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from ocula.models.qwen3 import EmbeddedReader
from ocula.training.qa import evaluation_questions, score_questions
from tests.fakes import FakeEncoder, frames


def observation(*, fovea=True):
    return FakeEncoder().encode(frames(1)[0], torch.tensor([0.3, 0.6]), fovea)


def records(count=4):
    return [
        dict(
            question_uid=f"q{i}",
            question_role="train",
            question="?",
            options=["A. a", "B. b"],
            answer="A",
        )
        for i in range(count)
    ]


class Reader:
    """Records what it is asked; every answer prefers the first letter."""

    def __init__(self):
        tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: [ord(text)])
        self.processor = SimpleNamespace(tokenizer=tokenizer)
        self.tokenizer = tokenizer
        self.calls = []

    def answer(self, observations, stamps, queries):
        self.calls.append((observations, stamps, queries))
        return [torch.tensor([2.0, 0.0]) for _ in queries]


def test_the_reader_reads_the_observations_once_and_never_sees_the_question_in_them():
    reader = Reader()
    observations = [observation(fovea=False), observation()]
    scores = score_questions(
        cast(EmbeddedReader, reader), observations, [0.0, 1.2], records(1), [(0, 0)]
    )
    assert [(s["uid"], s["rotation"], s["correct"]) for s in scores] == [("q0", 0, 1.0)]
    ((seen, stamps, ((prompt, ids),)),) = reader.calls
    assert seen == observations and stamps == [0.0, 1.2]
    assert prompt.startswith("?\nA. a\nB. b\n") and ids.tolist() == [65, 66]


def test_an_incomplete_answer_batch_is_an_error():
    reader = Reader()
    reader.answer = lambda observations, stamps, queries: []
    with pytest.raises(ValueError):
        score_questions(cast(EmbeddedReader, reader), [observation()], [0.0], records(1), [(0, 0)])


def test_multiple_choice_scores_the_rotated_correct_letter():
    scores = score_questions(
        cast(EmbeddedReader, Reader()), [observation()], [0.0], records(2), [(0, 0), (1, 1)]
    )
    assert [(s["uid"], s["rotation"]) for s in scores] == [("q0", 0), ("q1", 1)]
    for row in scores:
        assert row["logp"] <= 0 and row["correct"] in (0.0, 1.0)
        assert len(row["option_logp"]) == 2
        assert min(abs(row["logp"] - v) for v in row["option_logp"]) < 1e-5
        assert abs(sum(math.exp(v) for v in row["option_logp"]) - 1) < 1e-4


def test_evaluation_questions_are_every_mcq_in_a_fixed_seed_keyed_order():
    # a repeated uid is asked once and an open-text record never
    rows = [*records(3), records()[0], dict(records()[3], task_type="open")]
    plan = evaluation_questions(rows, seed=2, video=("s", "v"))
    asked = [(rows[index]["question_uid"], rotation) for index, rotation in plan]
    assert sorted(uid for uid, _ in asked) == ["q0", "q1", "q2"]
    assert all(rotation in (0, 1) for _, rotation in asked)
    reverse = list(reversed(rows))
    again = evaluation_questions(reverse, seed=2, video=("s", "v"))
    assert [(reverse[index]["question_uid"], rotation) for index, rotation in again] == asked
