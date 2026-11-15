import pytest

from farabi.eval.types import GenResult, ToolCall
from farabi.models.fake import FakeGenerator, parse_tool_calls


def test_parse_one_valid_call():
    calls, bad = parse_tool_calls('<tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>')
    assert calls == [ToolCall("add", {"a": 1, "b": 2})] and bad is False


def test_parse_broken_json_is_malformed_not_an_exception():
    calls, bad = parse_tool_calls('<tool_call>{"name":"add","arguments":{"a":1,</tool_call>')
    assert calls == [] and bad is True


def test_parse_plain_text_has_no_calls_and_is_not_malformed():
    calls, bad = parse_tool_calls("The answer is 3.")
    assert calls == [] and bad is False


def test_parse_arguments_not_a_dict_is_malformed():
    calls, bad = parse_tool_calls('<tool_call>{"name":"add","arguments":"{\\"a\\":1}"}</tool_call>')
    assert calls == [] and bad is True


def test_parse_json_the_decoder_cannot_hold_is_malformed_not_an_exception():
    # json.loads raises plain ValueError past 4,300 integer digits and RecursionError on deep nesting
    huge = '<tool_call>{"name":"a","arguments":{"x":' + "1" * 5000 + "}}</tool_call>"
    deep = '<tool_call>{"name":"a","arguments":{"x":' + "[" * 100_000 + "]" * 100_000 + "}}</tool_call>"
    assert parse_tool_calls(huge) == ([], True)
    assert parse_tool_calls(deep) == ([], True)


def test_fake_generator_replays_script_in_order():
    call = '<tool_call>{"name":"add","arguments":{"a":1,"b":2}}</tool_call>'
    gen = FakeGenerator(["hello", call])
    first = gen.generate([{"role": "user", "content": "hi"}], None, 16, seed=0)
    second = gen.generate([{"role": "user", "content": "add"}], [], 16, seed=0)
    assert isinstance(first, GenResult)
    assert first.text == "hello" and first.tool_calls == [] and first.malformed is False
    assert second.text == call and second.tool_calls == [ToolCall("add", {"a": 1, "b": 2})]
    assert second.malformed is False


def test_fake_generator_exhausted_raises_index_error():
    gen = FakeGenerator(["only"])
    gen.generate([], None, 8, seed=0)
    with pytest.raises(IndexError):
        gen.generate([], None, 8, seed=0)
