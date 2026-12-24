"""Reasoning suite: questions with a numeric or option-letter answer.

Item format, one JSON object per line: {"id", "question", "answer", "split": "dev"|"heldout"}.
The question goes to the model as the user message, unchanged, with no tools.
"""

from decimal import Decimal, InvalidOperation
import re
from pathlib import Path

from farabi.eval.toolcall import load_items
from farabi.eval.types import Generator

MAX_NEW_TOKENS = 512
EXTRACTOR_VERSION = "v3-signed-scientific"
LETTERS = "ABCDEFGHIJ"
_NUMBER = re.compile(r"(?<![\d.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
_MARKER = re.compile(r"(?:####|final answer\s*(?::|-(?![\d.])|(?=-[\d.])))\s*(.+)$", re.IGNORECASE | re.MULTILINE)
# "I" followed by a lower-case word or an apostrophe ("I hope", "I'm") is the pronoun, not option I.
_LETTER = re.compile(
    rf"(?<![A-Za-z0-9])(?:[{LETTERS.replace('I', '')}]|I(?!\s+[a-z]|['’]))(?![A-Za-z0-9])"
)


def _as_number(text: str) -> Decimal | None:
    text = text.replace(",", "").strip()
    try:
        return Decimal(text) if _NUMBER.fullmatch(text) else None
    except InvalidOperation:
        return None


def _extract_number(text: str) -> Decimal | None:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    last = next(reversed(list(_NUMBER.finditer(text))), None)
    if last is None or re.search(r"\d\s*/\s*$", text[:last.start()]):
        return None
    return _as_number(last.group())


def _extract_letter(text: str) -> str | None:
    found = _LETTER.findall(text)
    return found[-1] if found else None


def _extract_with_marker(text: str, extractor):
    matches = _MARKER.findall(text)
    if matches:
        val = extractor(matches[-1])
        if val is not None:
            return val
    return extractor(text)


def score_answer(text: str, gold: str) -> float:
    """1.0 if the marker-line answer or fallback last number/letter in text equals gold.

    Checks the last line matching ``####`` or ``final answer:``/``final answer -`` first,
    then falls back to the last number (gold numeric) or last option letter (gold A-J) in text.
    Thousands separators are ignored. An option letter is an upper-case A-J standing alone,
    so "(C)" and "is C." count; the pronoun "I" ("I hope", "I'm") does not.
    Raises ValueError for a gold that is neither.
    """
    number = _as_number(gold)
    if number is not None:
        extracted = _extract_with_marker(text, _extract_number)
        return float(extracted == number)
    letter = gold.strip().upper()
    if len(letter) == 1 and letter in LETTERS:
        extracted = _extract_with_marker(text, _extract_letter)
        return float(extracted == letter)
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
