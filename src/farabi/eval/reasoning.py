"""Reasoning suite: questions with a numeric or option-letter answer.

Item format, one JSON object per line: {"id", "question", "answer", "split": "dev"|"heldout"}.
The question goes to the model as the user message, unchanged, with no tools.
"""

import re
from pathlib import Path

from farabi.eval.toolcall import load_items
from farabi.eval.types import Generator

MAX_NEW_TOKENS = 512
LETTERS = "ABCDEFGHIJ"
_NUMBER = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?")
# "I" followed by a lower-case word or an apostrophe ("I hope", "I'm") is the pronoun, not option I.
_LETTER = re.compile(
    rf"(?<![A-Za-z0-9])(?:[{LETTERS.replace('I', '')}]|I(?!\s+[a-z]|['’]))(?![A-Za-z0-9])"
)


def _as_number(text: str) -> float | None:
    text = text.replace(",", "").strip()
    return float(text) if _NUMBER.fullmatch(text) else None


def score_answer(text: str, gold: str) -> float:
    """1.0 if the last number (gold numeric) or last option letter (gold A-J) in text equals gold.

    Thousands separators are ignored. An option letter is an upper-case A-J standing alone,
    so "(C)" and "is C." count; the pronoun "I" ("I hope", "I'm") does not.
    Raises ValueError for a gold that is neither.
    """
    number = _as_number(gold)
    if number is not None:
        found = _NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3})", "", text))
        return float(bool(found) and abs(float(found[-1]) - number) < 1e-6)
    letter = gold.strip().upper()
    if len(letter) == 1 and letter in LETTERS:
        found = _LETTER.findall(text)
        return float(bool(found) and found[-1] == letter)
    raise ValueError(f"gold answer {gold!r} is neither a number nor an option letter A-J")


def load_reasoning(path: Path, split: str) -> list[dict]:
    """The items of one split. Raises ValueError on an item whose answer cannot be scored."""
    items = load_items(path, split)
    for item in items:
        try:
            score_answer("", str(item["answer"]))
        except ValueError as e:
            raise ValueError(f"item {item['id']!r}: {e}") from None
    return items


def run_reasoning(gen: Generator, items: list[dict], seed: int) -> list[float]:
    """One score per item, in item order."""
    scores = []
    for item in items:
        r = gen.generate([{"role": "user", "content": item["question"]}], None, MAX_NEW_TOKENS, seed)
        scores.append(score_answer(r.text, str(item["answer"])))
    return scores
