import pytest

from farabi.eval.formats import (
    PARSERS,
    detect_format,
    get_parser,
    parse_function_equals,
    parse_function_name,
    parse_json_tags,
)
from farabi.eval.toolcall import score_call
from farabi.eval.types import ToolCall

TOOLS = [{"type": "function", "function": {"name": "add", "parameters": {"type": "object", "properties": {
    "a": {"type": "integer"}, "label": {"type": "string"}, "xs": {"type": "array"}}}}}]


def test_function_equals_reads_typed_values():
    raw = ("ok\n<tool_call>\n<function=add>\n<parameter=a>\n17\n</parameter>\n<parameter=label>\n42\n</parameter>\n"
           "<parameter=xs>\n[1, 2]\n</parameter>\n</function>\n</tool_call>")
    assert parse_function_equals(raw, TOOLS) == ([ToolCall("add", {"a": 17, "label": "42", "xs": [1, 2]})], False)


def test_function_equals_unclosed_is_malformed():
    assert parse_function_equals("<tool_call>\n<function=add>\n<parameter=a>1", TOOLS) == ([], True)


def test_function_equals_two_calls():
    one = "<tool_call><function=add><parameter=a>1</parameter></function></tool_call>"
    calls, bad = parse_function_equals(one + "\n" + one.replace(">1<", ">2<"), TOOLS)
    assert [c.arguments["a"] for c in calls] == [1, 2] and bad is False


def test_function_name_reads_cdata_and_types():
    raw = '<function name="add"><param name="a">3</param><param name="label"><![CDATA[a < b\nc]]></param></function>'
    assert parse_function_name(raw, TOOLS) == ([ToolCall("add", {"a": 3, "label": "a < b\nc"})], False)


def test_function_name_unclosed_is_malformed():
    assert parse_function_name('<function name="add"><param name="a">3</param>', TOOLS) == ([], True)


def test_plain_text_has_no_calls_in_any_format():
    for parse in PARSERS.values():
        assert parse("The answer is 42.", TOOLS) == ([], False)


def test_no_parser_raises_on_junk():
    junk = ["<tool_call>", "<function=", '<function name="', "<tool_call><function=x><parameter=y>", "\x00" * 50]
    for parse in PARSERS.values():
        for text in junk:
            parse(text, None)


def test_detect_format_from_template_text():
    assert detect_format("... <function=example_function_name> ...") == "function-equals"
    assert detect_format('... <function name="function-name"> ...') == "function-name"
    assert detect_format("... <tool_call>{json}</tool_call> ...") == "json-tags"
    assert detect_format(None) == "json-tags"


GOLD = [{"name": "area", "arguments": {"base": [10], "unit": ["units", ""]}}]


def test_alternatives_accept_any_listed_value_and_optional_omission():
    assert score_call([ToolCall("area", {"base": 10})], GOLD, alternatives=True) == 1.0
    assert score_call([ToolCall("area", {"base": "10", "unit": "Units"})], GOLD, alternatives=True) == 1.0
    assert score_call([ToolCall("area", {"base": 11})], GOLD, alternatives=True) == 0.0
    assert score_call([ToolCall("area", {"unit": "units"})], GOLD, alternatives=True) == 0.0


def test_alternatives_refuse_an_argument_the_gold_does_not_list():
    assert score_call([ToolCall("area", {"base": 10, "colour": "red"})], GOLD, alternatives=True) == 0.0


def test_alternatives_parallel_calls_match_in_any_order():
    gold = [{"name": "play", "arguments": {"artist": ["A"], "n": [20]}}, {"name": "play", "arguments": {"artist": ["B"], "n": [15]}}]
    pred = [ToolCall("play", {"artist": "B", "n": 15}), ToolCall("play", {"artist": "A", "n": 20})]
    assert score_call(pred, gold, alternatives=True) == 1.0
    assert score_call(pred[:1] * 2, gold, alternatives=True) == 0.0


def test_alternatives_dotted_and_underscored_names_are_one_name():
    gold = [{"name": "math.sqrt", "arguments": {"x": [4]}}]
    assert score_call([ToolCall("math_sqrt", {"x": 4})], gold, alternatives=True) == 1.0


def test_alternatives_nested_dict_and_bool_not_number():
    gold = [{"name": "f", "arguments": {"opts": [{"deep": [True], "k": ["v", ""]}]}}]
    assert score_call([ToolCall("f", {"opts": {"deep": True}})], gold, alternatives=True) == 1.0
    assert score_call([ToolCall("f", {"opts": {"deep": 1}})], gold, alternatives=True) == 0.0


def test_plain_mode_is_unchanged_and_ordered():
    gold = [{"name": "a", "arguments": {"x": 1}}, {"name": "b", "arguments": {}}]
    assert score_call([ToolCall("a", {"x": 1}), ToolCall("b", {})], gold) == 1.0
    assert score_call([ToolCall("b", {}), ToolCall("a", {"x": 1})], gold) == 0.0


def test_strict_v1_rejects_python_literal_eval():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "flag": {"type": "boolean"}, "xs": {"type": "array"}, "d": {"type": "object"}, "s": {"type": "string"}}}}}]
    raw = ('<function name="f"><param name="flag">True</param><param name="xs">[\'a\', \'b\']</param>'
           '<param name="d">{\'k\': 1}</param><param name="s">True</param></function>')
    calls, bad = parse_function_name(raw, tools, mode="strict-v1")
    assert calls[0].arguments == {"flag": "True", "xs": "['a', 'b']", "d": "{'k': 1}", "s": "True"} and bad is False


def test_xml_pylit_v1_opt_in_reads_python_literals():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "flag": {"type": "boolean"}, "xs": {"type": "array"}, "d": {"type": "object"}, "s": {"type": "string"}}}}}]
    raw = ('<function name="f"><param name="flag">True</param><param name="xs">[\'a\', \'b\']</param>'
           '<param name="d">{\'k\': 1}</param><param name="s">True</param></function>')
    calls, bad = parse_function_name(raw, tools, mode="xml-pylit-v1")
    assert calls[0].arguments == {"flag": True, "xs": ["a", "b"], "d": {"k": 1}, "s": "True"} and bad is False


def test_unclosed_inner_param_sets_malformed():
    raw_name = '<function name="f"><param name="flag">true</param><param name="name">unclosed</function>'
    calls, bad = parse_function_name(raw_name, None)
    assert bad is True and calls == []

    raw_eq = '<tool_call><function=f><parameter=a>1</parameter><parameter=b>unclosed</function></tool_call>'
    calls_eq, bad_eq = parse_function_equals(raw_eq, None)
    assert bad_eq is True and calls_eq == []


def test_unknown_parser_mode_raises():
    with pytest.raises(ValueError, match="parser mode"):
        parse_function_name('<function name="f"></function>', None, mode="loose")
    with pytest.raises(ValueError, match="parser mode"):
        parse_function_equals("", None, mode="loose")
    with pytest.raises(ValueError, match="parser mode"):
        parse_json_tags("", None, mode="loose")
    with pytest.raises(ValueError, match="parser mode"):
        get_parser("function-name", mode="loose")


def test_get_parser_and_default_strict_mode():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "flag": {"type": "boolean"}}}}}]
    raw = '<tool_call><function=f><parameter=flag>True</parameter></function></tool_call>'
    assert get_parser("function-equals")(raw, tools) == ([ToolCall("f", {"flag": "True"})], False)
    assert get_parser("function-equals", mode="xml-pylit-v1")(raw, tools) == ([ToolCall("f", {"flag": True})], False)
    assert get_parser("json-tags")('<tool_call>{"name": "f", "arguments": {"flag": true}}</tool_call>', tools) == (
        [ToolCall("f", {"flag": True})], False
    )


def test_unclosed_param_omits_only_bad_call_and_keeps_valid_sibling():
    good = '<function name="add"><param name="a">1</param></function>'
    bad_call = '<function name="add"><param name="a">2</param><param name="label">unclosed</function>'
    calls, bad = parse_function_name(good + "\n" + bad_call, TOOLS)
    assert calls == [ToolCall("add", {"a": 1})] and bad is True


def test_non_last_unclosed_param_sets_malformed():
    raw_name = '<function name="f"><param name="a">1<param name="b">2</param></function>'
    calls, bad = parse_function_name(raw_name, None)
    assert bad is True and calls == []

    raw_eq = '<tool_call><function=f><parameter=a>1<parameter=b>2</parameter></function></tool_call>'
    calls_eq, bad_eq = parse_function_equals(raw_eq, None)
    assert bad_eq is True and calls_eq == []

    # CDATA may legitimately contain literal tag-like text.
    cdata_ok = '<function name="add"><param name="label"><![CDATA[<param name="x">1</param>]]></param></function>'
    calls_ok, bad_ok = parse_function_name(cdata_ok, TOOLS)
    assert bad_ok is False and calls_ok == [ToolCall("add", {"label": '<param name="x">1</param>'})]
