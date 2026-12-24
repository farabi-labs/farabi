"""Tool-calling suite: load items, score predicted calls against gold calls.

Item format, one JSON object per line:
{"id", "messages", "tools", "gold": [{"name", "arguments"}], "split": "dev"|"heldout"}
"""

from decimal import Decimal, InvalidOperation
import json
import re
from pathlib import Path

from farabi.eval.types import Generator, ToolCall

SPLITS = ("dev", "heldout")
NORM_MODES = ("bfcl-loose", "strict")
MAX_NEW_TOKENS = 512
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def _validate_norm_mode(norm_mode: str) -> str:
    if norm_mode not in NORM_MODES:
        raise ValueError(f"unknown norm_mode {norm_mode!r}; expected one of {NORM_MODES}")
    return norm_mode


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


def score_call(
    pred: list[ToolCall],
    gold: list[dict],
    alternatives: bool = False,
    *,
    norm_mode: str = "bfcl-loose",
) -> float:
    """1.0 if the same tool names in the same order with equal normalized arguments, else 0.0.

    With alternatives=True the gold is in BFCL's form: every gold argument is a list of
    acceptable values, "" in that list means the argument may be left out, and parallel
    calls may come in any order.
    """
    _validate_norm_mode(norm_mode)
    if len(pred) != len(gold):
        return 0.0
    if alternatives:
        # An earlier flexible gold call may need to give up its first match.
        edges = [[j for j, p in enumerate(pred) if _call_fits(p, g, norm_mode)] for g in gold]
        assigned: dict[int, int] = {}

        def match(i: int, seen: set[int]) -> bool:
            for j in edges[i]:
                if j in seen:
                    continue
                seen.add(j)
                if j not in assigned or match(assigned[j], seen):
                    assigned[j] = i
                    return True
            return False

        return float(all(match(i, set()) for i in range(len(gold))))
    for p, g in zip(pred, gold):
        if p.name != g["name"] or _norm(p.arguments) != _norm(g["arguments"]):
            return 0.0
    return 1.0


def run_toolcall(
    gen: Generator,
    items: list[dict],
    seed: int,
    *,
    norm_mode: str = "bfcl-loose",
) -> list[float]:
    """One score per item, in item order. A malformed output scores 0.0 and the run goes on."""
    _validate_norm_mode(norm_mode)
    scores = []
    for item in items:
        result = gen.generate(item["messages"], item["tools"], MAX_NEW_TOKENS, seed)
        alt = bool(item.get("gold_alternatives"))
        scores.append(
            0.0 if result.malformed or not result.text.strip() else score_call(result.tool_calls, item["gold"], alt, norm_mode=norm_mode)
        )
    return scores


def split_toolcall_submetrics(items: list[dict], scores: list[float]) -> dict[str, float]:
    """Return overall, execution, and abstention tool-calling means, omitting empty buckets."""
    if len(items) != len(scores):
        raise ValueError(f"items ({len(items)}) and scores ({len(scores)}) must have the same length")
    if not items:
        return {}
    exec_scores: list[float] = []
    abstention_scores: list[float] = []
    for item, score in zip(items, scores):
        is_abstention = "irrelevance" in item.get("category", "") or not item.get("gold")
        (abstention_scores if is_abstention else exec_scores).append(score)
    out = {"toolcall_overall": sum(scores) / len(scores)}
    if exec_scores:
        out["toolcall_exec"] = sum(exec_scores) / len(exec_scores)
    if abstention_scores:
        out["toolcall_abstention"] = sum(abstention_scores) / len(abstention_scores)
    return out


def _norm(value):
    """Numeric strings become numbers, strings are stripped; bools stay distinct from numbers."""
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_norm(v) for v in value]
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", Decimal(str(value)))
    if isinstance(value, str):
        text = value.strip()
        if _NUMBER.fullmatch(text):
            try:
                return ("num", Decimal(text))
            except InvalidOperation:
                pass
        return ("str", text)
    return value


_LOOSE = re.compile(r"[ ,./\\\-_*^]")


def _call_fits(pred: ToolCall, gold: dict, norm_mode: str = "bfcl-loose") -> bool:
    # In bfcl-loose mode, "math.sqrt" and "math_sqrt" are treated as one name.
    if norm_mode == "strict":
        if pred.name != gold["name"]:
            return False
    elif pred.name.replace(".", "_") != gold["name"].replace(".", "_"):
        return False
    return _dict_fits(pred.arguments, gold["arguments"], norm_mode)


def _dict_fits(value: dict, accepted: dict, norm_mode: str = "bfcl-loose") -> bool:
    if any(k not in accepted for k in value):
        return False
    for key, options in accepted.items():
        options = options if isinstance(options, list) else [options]
        if key not in value:
            if "" not in options:
                return False
        elif not any(_fits(value[key], o, norm_mode) for o in options):
            return False
    return True


def _fits(value, option, norm_mode: str = "bfcl-loose") -> bool:
    """One predicted value against one acceptable value, as loosely as BFCL's own checker."""
    if isinstance(option, dict):
        return isinstance(value, dict) and _dict_fits(value, option, norm_mode)
    if isinstance(option, list):
        return (
            isinstance(value, list)
            and len(value) == len(option)
            and all(_fits(v, o, norm_mode) for v, o in zip(value, option))
        )
    a, b = _norm(value), _norm(option)
    if a == b:
        return True
    if norm_mode == "bfcl-loose" and isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] == "str":
        return _LOOSE.sub("", a[1]).lower().replace("'", '"') == _LOOSE.sub("", b[1]).lower().replace("'", '"')
    return False
