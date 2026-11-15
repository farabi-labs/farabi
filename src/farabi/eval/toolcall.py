"""Tool-calling suite: load items, score predicted calls against gold calls.

Item format, one JSON object per line:
{"id", "messages", "tools", "gold": [{"name", "arguments"}], "split": "dev"|"heldout"}
"""

import json
import re
from pathlib import Path

from farabi.eval.types import Generator, ToolCall

SPLITS = ("dev", "heldout")
MAX_NEW_TOKENS = 512
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def load_items(path: Path, split: str) -> list[dict]:
    """The items of one split, in file order. Raises ValueError on an item without a valid split."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    items = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("split") not in SPLITS:
            raise ValueError(f"item {item.get('id')!r} has no valid split: {item.get('split')!r}")
        if item["split"] == split:
            items.append(item)
    return items


def score_call(pred: list[ToolCall], gold: list[dict]) -> float:
    """1.0 if the same tool names in the same order with equal normalized arguments, else 0.0."""
    if len(pred) != len(gold):
        return 0.0
    for p, g in zip(pred, gold):
        if p.name != g["name"] or _norm(p.arguments) != _norm(g["arguments"]):
            return 0.0
    return 1.0


def run_toolcall(gen: Generator, items: list[dict], seed: int) -> list[float]:
    """One score per item, in item order. A malformed output scores 0.0 and the run goes on."""
    scores = []
    for item in items:
        result = gen.generate(item["messages"], item["tools"], MAX_NEW_TOKENS, seed)
        scores.append(0.0 if result.malformed else score_call(result.tool_calls, item["gold"]))
    return scores


def _norm(value):
    """Numeric strings become numbers, strings are stripped; bools stay distinct from numbers."""
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_norm(v) for v in value]
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", float(value))
    if isinstance(value, str):
        text = value.strip()
        return ("num", float(text)) if _NUMBER.fullmatch(text) else ("str", text)
    return value
