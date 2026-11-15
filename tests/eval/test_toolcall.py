import json
from pathlib import Path

import pytest

from farabi.eval.toolcall import load_items, run_toolcall, score_call
from farabi.eval.types import ToolCall
from farabi.models.fake import FakeGenerator

FIXTURE = Path(__file__).parent / "fixtures" / "toolcall_tiny.jsonl"
GOOD_CALL = '<tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>'
ADD_GOLD = [{"name": "add", "arguments": {"a": 1, "b": 2}}]


def _item(item_id: str, gold: list[dict]) -> dict:
    messages = [{"role": "user", "content": "What is 1 plus 2?"}]
    return {"id": item_id, "messages": messages, "tools": [], "gold": gold, "split": "dev"}


def test_exact_match_scores_one():
    assert score_call([ToolCall("add", {"a": 1, "b": 2})], ADD_GOLD) == 1.0


def test_wrong_tool_name_scores_zero():
    assert score_call([ToolCall("sub", {"a": 1, "b": 2})], ADD_GOLD) == 0.0


def test_numeric_string_equals_number():
    assert score_call([ToolCall("add", {"a": "1"})], [{"name": "add", "arguments": {"a": 1}}]) == 1.0
    assert score_call([ToolCall("add", {"a": " 1.0 "})], [{"name": "add", "arguments": {"a": 1}}]) == 1.0
    assert score_call([ToolCall("add", {"a": "2"})], [{"name": "add", "arguments": {"a": 1}}]) == 0.0
    # Whitespace is stripped from strings and key order is ignored.
    pred = [ToolCall("greet", {"who": " Ada ", "n": 2})]
    assert score_call(pred, [{"name": "greet", "arguments": {"n": 2, "who": "Ada"}}]) == 1.0
    # A boolean is not a number, and a missing argument is wrong.
    assert score_call([ToolCall("add", {"a": True})], [{"name": "add", "arguments": {"a": 1}}]) == 0.0
    assert score_call([ToolCall("add", {"a": 1})], ADD_GOLD) == 0.0


def test_extra_call_scores_zero():
    pred = [ToolCall("add", {"a": 1, "b": 2}), ToolCall("add", {"a": 1, "b": 2})]
    assert score_call(pred, ADD_GOLD) == 0.0


def test_no_call_when_gold_expects_none_scores_one():
    assert score_call([], []) == 1.0
    assert score_call([ToolCall("add", {"a": 1, "b": 2})], []) == 0.0


def test_malformed_output_scores_zero_and_run_continues():
    two_items = [_item("a", ADD_GOLD), _item("b", ADD_GOLD)]
    gen = FakeGenerator(["<tool_call>{bad", GOOD_CALL])
    assert run_toolcall(gen, two_items, seed=0) == [0.0, 1.0]


def test_load_items_filters_by_split():
    dev = load_items(FIXTURE, "dev")
    heldout = load_items(FIXTURE, "heldout")
    assert [i["id"] for i in dev] == ["dev-add", "dev-chat"]
    assert [i["id"] for i in heldout] == ["heldout-add"]
    assert set(dev[0]) == {"id", "messages", "tools", "gold", "split"}


def test_load_items_rejects_item_without_split(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text(json.dumps({"id": "no-split-7", "messages": [], "tools": [], "gold": []}) + "\n")
    with pytest.raises(ValueError, match="no-split-7"):
        load_items(path, "dev")
