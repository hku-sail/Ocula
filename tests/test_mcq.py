"""Real dataset option counts and answer identity under every rotation."""

from types import SimpleNamespace

import pytest
import torch

from ocula.data.mcq import (
    format_mcq_prompt,
    format_options,
    mcq_query,
    rotated_options,
    score_option_logits,
)


@pytest.mark.parametrize("count", [2, 3, 4, 5, 6, 7, 8, 26])
def test_every_rotation_preserves_correct_option_content(count):
    # TOMATO uses up to seven options; the downloaded LLaVA MCQ set includes eight.
    contents = [f"choice {i}" for i in range(count)]
    for answer in range(count):
        record = dict(
            question="Which choice?",
            options=[f"{chr(65 + i)}. {text}" for i, text in enumerate(contents)],
            answer=chr(65 + answer),
        )
        original_options = record["options"].copy()
        for rotation in range(count):
            rotated, target = rotated_options(record, rotation)
            assert target == (answer - rotation) % count
            assert rotated["options"][target] == f"{chr(65 + target)}. {contents[answer]}"
            assert record["options"] == original_options
            assert format_mcq_prompt(rotated).startswith("Which choice?\nA. ")
            assert "\n".join(rotated["options"]) in format_mcq_prompt(rotated)


def test_unprefixed_option_keeps_internal_period():
    record = dict(question="Where?", options=["Room No. 1", "Room No. 2"], answer="B")
    rotated, target = rotated_options(record, 1)
    assert rotated["options"] == ["A. Room No. 2", "B. Room No. 1"]
    assert target == 0


def test_a_query_is_the_rotated_prompt_the_letter_ids_and_the_correct_letter():
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: [ord(text)])
    record = dict(question="Which?", options=["A. x", "B. y", "C. z"], answer="C")
    prompt, ids, target = mcq_query(record, 1, tokenizer)
    rotated, expected = rotated_options(record, 1)
    assert prompt == format_mcq_prompt(rotated) and target == expected == 1
    assert ids.tolist() == [65, 66, 67]


@pytest.mark.parametrize("options", ["yes", ["one", None], {"a": "one", "b": "two"}])
def test_options_must_be_a_sequence_of_texts(options):
    with pytest.raises(ValueError, match="MCQ options"):
        format_options(options)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_logits_cannot_produce_a_winning_letter(value):
    with pytest.raises(ValueError, match="finite"):
        score_option_logits(torch.tensor([value, 1.0]), ["A", "B"])
