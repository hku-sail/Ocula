"""Multiple-choice prompts: option rotation and answer-letter tokens."""

from __future__ import annotations

import re
from collections.abc import Sequence
from string import ascii_uppercase
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

LETTERS = tuple(ascii_uppercase)


def format_options(options: Sequence[str], rotation: int = 0) -> list[str]:
    """Label 2-26 options as `A. ...`, shifted cyclically by `rotation`."""
    if (
        isinstance(options, str)
        or not isinstance(options, Sequence)
        or not all(isinstance(o, str) for o in options)
    ):
        raise ValueError("MCQ options must be a sequence of option texts")
    if not 2 <= len(options) <= len(LETTERS):
        raise ValueError(f"MCQ requires 2 to {len(LETTERS)} options, got {len(options)}")
    contents = [re.sub(r"^[A-Z]\.\s", "", option) for option in options]
    if any(not content.strip() for content in contents):
        raise ValueError("MCQ options must be non-empty")
    count = len(contents)
    return [f"{LETTERS[p]}. {contents[(p + rotation) % count]}" for p in range(count)]


def format_mcq_prompt(record: dict) -> str:
    """The question, one option per line, and the instruction to answer with a letter."""
    options = "\n".join(str(option) for option in record["options"])
    return f"{record['question']}\n{options}\nAnswer with only the letter of the correct option."


def rotated_options(record: dict, rotation: int) -> tuple[dict, int]:
    """Shift the options cyclically (against letter bias); returns the record and
    the index of the correct letter after the shift."""
    options = format_options(record["options"], rotation)
    return {**record, "options": options}, (LETTERS.index(record["answer"]) - rotation) % len(
        options
    )


def mcq_inference_query(
    question: str, options: Sequence[str], tokenizer: PreTrainedTokenizerBase
) -> tuple[str, list[str], list[str], torch.Tensor]:
    """Gold-free MCQ query (rotation=0): (prompt, formatted options, letters, token ids)."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    formatted = format_options(options, rotation=0)
    letters = list(LETTERS[: len(formatted)])
    prompt = format_mcq_prompt(dict(question=question, options=formatted))
    return prompt, formatted, letters, answer_token_ids(tokenizer, tuple(letters))


def mcq_query(
    record: dict, rotation: int, tokenizer: PreTrainedTokenizerBase
) -> tuple[str, torch.Tensor, int]:
    """A record's query under `rotation`: the prompt, one token id per answer letter, and the
    index of the correct letter."""
    rotated, target = rotated_options(record, rotation)
    letters = LETTERS[: len(record["options"])]
    return format_mcq_prompt(rotated), answer_token_ids(tokenizer, letters), target


def answer_token_ids(tokenizer: PreTrainedTokenizerBase, letters: tuple[str, ...]) -> torch.Tensor:
    """One token id per answer letter; the Reader is scored on these only."""
    encoded = [tokenizer.encode(letter, add_special_tokens=False) for letter in letters]
    if any(len(tokens) != 1 for tokens in encoded):
        raise ValueError(f"answer letters are not single tokens: {encoded}")
    return torch.tensor([tokens[0] for tokens in encoded])


def score_option_logits(
    logits: torch.Tensor, letters: Sequence[str]
) -> tuple[str, dict[str, float]]:
    """Winning letter from fp32 candidate logits and exact CPU float64 log-probabilities."""
    values = logits.detach().float().cpu()
    if values.ndim != 1 or len(values) != len(letters):
        raise ValueError("option logits must match the number of answer letters")
    if not values.isfinite().all():
        raise ValueError("option logits must be finite")
    prediction = letters[int(values.argmax())]
    # Export in float64: even an unrounded float32 log-softmax can collapse
    # two distinct logits to a tie and change a downstream letter argmax.
    exact = dict(zip(letters, F.log_softmax(values.double(), -1).tolist(), strict=True))
    return prediction, exact
