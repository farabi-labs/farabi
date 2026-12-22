"""Download the evaluation sets and convert them to the lab's item formats.

Writes data/eval/toolcall.jsonl (BFCL v3 single-turn, Apache-2.0), data/eval/reasoning.jsonl
(GSM8K-Platinum, MIT) and data/eval/sandbox.json. Splits are fixed by a hash of the item id,
and each file is stored in hash order, so the first N items of a split are a fair sample.

Run from the repository root:  uv run python scripts/prepare_eval_data.py
"""

import hashlib
import json
import urllib.request
from pathlib import Path

from datasets import load_dataset

BFCL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
WITH_CALLS = ["simple", "multiple", "parallel", "parallel_multiple",
              "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]
NO_CALL = ["irrelevance", "live_irrelevance"]
BAD_IDS = {"live_multiple_1052-79-0"}
TYPES = {"dict": "object", "float": "number", "tuple": "array", "integer": "integer", "string": "string",
         "boolean": "boolean", "array": "array", "number": "number", "object": "object", "null": "null"}
OUT = Path("data/eval")


def _digest(item_id: str) -> str:
    return hashlib.sha1(item_id.encode()).hexdigest()


def _split(key: str) -> str:
    return "heldout" if int(_digest(key), 16) % 2 else "dev"


def _first_user_key(item: dict) -> str:
    """Normalized key of the first user message (lowercased, collapsed whitespace)."""
    for msg in item.get("messages", []):
        if msg.get("role") == "user":
            return " ".join(str(msg.get("content", "")).lower().split())
    return ""


def assign_grouped_splits(items: list[dict], pinned_dev_ids: set[str]) -> list[dict]:
    """Drop BAD_IDS, group by normalized first user message, and assign leak-free splits."""
    groups: dict[str, list[dict]] = {}
    for item in items:
        if item["id"] in BAD_IDS:
            continue
        groups.setdefault(_first_user_key(item), []).append(item)
    out: list[dict] = []
    for key, group in groups.items():
        split = "dev" if any(item["id"] in pinned_dev_ids for item in group) else _split(key)
        for item in group:
            out.append({**item, "split": split})
    return sorted(out, key=lambda i: _digest(i["id"]))


def _lines(url: str) -> list[dict]:
    with urllib.request.urlopen(url) as r:
        return [json.loads(line) for line in r.read().decode().splitlines() if line.strip()]


def _schema(node):
    """BFCL writes Python type names; chat templates expect JSON Schema names."""
    if isinstance(node, dict):
        out = {k: _schema(v) for k, v in node.items()}
        if isinstance(node.get("type"), str):
            mapped = TYPES.get(node["type"].lower())
            if mapped is None:
                out.pop("type")  # "any" and other non-schema names: leave the type open
            else:
                out["type"] = mapped
        return out
    if isinstance(node, list):
        return [_schema(v) for v in node]
    return node


def toolcall_items(pinned_dev_ids: set[str] | None = None) -> list[dict]:
    items = []
    for category in WITH_CALLS + NO_CALL:
        answers = {}
        if category in WITH_CALLS:
            answers = {a["id"]: a["ground_truth"] for a in _lines(f"{BFCL}/possible_answer/BFCL_v3_{category}.json")}
        for q in _lines(f"{BFCL}/BFCL_v3_{category}.json"):
            gold = [{"name": name, "arguments": args} for call in answers.get(q["id"], []) for name, args in call.items()]
            items.append({
                "id": q["id"], "category": category,
                "messages": q["question"][0],
                "tools": [{"type": "function", "function": _schema(f)} for f in q["function"]],
                "gold": gold, "gold_alternatives": True,
            })
    return assign_grouped_splits(items, pinned_dev_ids or set())


def reasoning_items() -> list[dict]:
    items = []
    for n, row in enumerate(load_dataset("madrylab/gsm8k-platinum", "main", split="test")):
        if row.get("cleaning_status") == "rejected":
            continue
        item_id = f"gsm8k-platinum-{n}"
        items.append({
            "id": item_id, "split": _split(item_id),
            "question": row["question"].strip() + "\n\nWork it out, then end your reply with the final number.",
            "answer": row["answer"].rsplit("####", 1)[1].strip().replace(",", ""),
        })
    return sorted(items, key=lambda i: _digest(i["id"]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    toolcall_path = OUT / "toolcall.jsonl"
    pinned_dev_ids: set[str] = set()
    if toolcall_path.exists():
        existing = [json.loads(line) for line in toolcall_path.read_text().splitlines() if line.strip()]
        pinned_dev_ids = {i["id"] for i in [x for x in existing if x.get("split") == "dev"][:200]}
    for name, items in (("toolcall", toolcall_items(pinned_dev_ids)), ("reasoning", reasoning_items())):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
        counts = {s: sum(i["split"] == s for i in items) for s in ("dev", "heldout")}
        print(name, counts)
    # Greedy decoding gives the same run for every seed, so one seed per task.
    (OUT / "sandbox.json").write_text(json.dumps({"n_tasks": 200, "seeds": [0]}))
    print("sandbox", {"n_tasks": 200, "seeds": [0]})


if __name__ == "__main__":
    main()
