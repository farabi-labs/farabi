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


def score_call(pred: list[ToolCall], gold: list[dict], alternatives: bool = False) -> float:
    """1.0 if the same tool names in the same order with equal normalized arguments, else 0.0.

    With alternatives=True the gold is in BFCL's form: every gold argument is a list of
    acceptable values, "" in that list means the argument may be left out, and parallel
    calls may come in any order.
    """
    if len(pred) != len(gold):
        return 0.0
    if alternatives:
        left = list(pred)
        for g in gold:
            hit = next((p for p in left if _call_fits(p, g)), None)
            if hit is None:
                return 0.0
            left.remove(hit)
        return 1.0
    for p, g in zip(pred, gold):
        if p.name != g["name"] or _norm(p.arguments) != _norm(g["arguments"]):
            return 0.0
    return 1.0


def run_toolcall(gen: Generator, items: list[dict], seed: int) -> list[float]:
    """One score per item, in item order. A malformed output scores 0.0 and the run goes on."""
    scores = []
    for item in items:
        result = gen.generate(item["messages"], item["tools"], MAX_NEW_TOKENS, seed)
        alt = bool(item.get("gold_alternatives"))
        scores.append(0.0 if result.malformed else score_call(result.tool_calls, item["gold"], alt))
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


_LOOSE = re.compile(r"[ ,./\\\-_*^]")


def _call_fits(pred: ToolCall, gold: dict) -> bool:
    # Some chat formats cannot carry a dot in a tool name, so "math.sqrt" and "math_sqrt" are one name.
    if pred.name.replace(".", "_") != gold["name"].replace(".", "_"):
        return False
    return _dict_fits(pred.arguments, gold["arguments"])


def _dict_fits(value: dict, accepted: dict) -> bool:
    if any(k not in accepted for k in value):
        return False
    for key, options in accepted.items():
        options = options if isinstance(options, list) else [options]
        if key not in value:
            if "" not in options:
                return False
        elif not any(_fits(value[key], o) for o in options):
            return False
    return True


def _fits(value, option) -> bool:
    """One predicted value against one acceptable value, as loosely as BFCL's own checker."""
    if isinstance(option, dict):
        return isinstance(value, dict) and _dict_fits(value, option)
    if isinstance(option, list):
        return isinstance(value, list) and len(value) == len(option) and all(map(_fits, value, option))
    a, b = _norm(value), _norm(option)
    if a == b:
        return True
    if isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] == "str":
        return _LOOSE.sub("", a[1]).lower().replace("'", '"') == _LOOSE.sub("", b[1]).lower().replace("'", '"')
    return False
