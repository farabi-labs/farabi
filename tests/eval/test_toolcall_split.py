import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_eval_data import BAD_IDS, _first_user_key, assign_grouped_splits


def _make_item(item_id: str, prompt: str, *, with_system: bool = False, category: str = "simple", gold=None) -> dict:
    messages = [{"role": "system", "content": "You are helpful."}] if with_system else []
    messages.append({"role": "user", "content": prompt})
    return {
        "id": item_id,
        "category": category,
        "messages": messages,
        "tools": [],
        "gold": gold if gold is not None else [{"name": "fn", "arguments": {}}],
    }


def test_assign_grouped_splits_zero_leakage_pins_dev_and_drops_bad_item():
    assert "live_multiple_1052-79-0" in BAD_IDS
    items = [
        _make_item("pinned-1", "What is the weather in Paris?"),
        _make_item("sibling-1", "  what is the   weather in paris?  ", with_system=True),
        _make_item("group-a-1", "Compute sqrt(16)."),
        _make_item("group-a-2", "compute  sqrt(16)."),
        _make_item("live_multiple_1052-79-0", "Bad empty gold item.", category="live_multiple", gold=[]),
    ]
    out = assign_grouped_splits(items, pinned_dev_ids={"pinned-1"})
    by_id = {item["id"]: item for item in out}

    assert "live_multiple_1052-79-0" not in by_id
    assert by_id["pinned-1"]["split"] == "dev"
    assert by_id["sibling-1"]["split"] == "dev"
    assert by_id["group-a-1"]["split"] == by_id["group-a-2"]["split"]
    assert by_id["group-a-1"]["split"] in ("dev", "heldout")


def test_committed_toolcall_jsonl_if_present_has_zero_leakage():
    path = ROOT / "data" / "eval" / "toolcall.jsonl"
    if not path.exists():
        pytest.skip("data/eval/toolcall.jsonl not present")

    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    dev_keys = {_first_user_key(i) for i in items if i["split"] == "dev"}
    heldout_keys = {_first_user_key(i) for i in items if i["split"] == "heldout"}

    assert dev_keys & heldout_keys == set()
    assert not any(i["id"] in BAD_IDS for i in items)
    empty_non_irr = [i["id"] for i in items if "irrelevance" not in i.get("category", "") and not i.get("gold")]
    assert empty_non_irr == []
