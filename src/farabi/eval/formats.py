"""Tool-call formats. Each model family writes calls its own way; all parse to the same ToolCall.

A parser takes the raw model text and the tool schemas, and returns (calls, malformed), like
farabi.eval.types.parse_tool_calls. None of them raises on bad model output.
"""

import json
import re

from farabi.eval.types import ToolCall, parse_tool_calls

# <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>
_EQ_CALL = re.compile(r"<tool_call>(.*?)(</tool_call>|\Z)", re.S)
_EQ_FUNC = re.compile(r"\s*<function=([^>\s]+)>(.*)</function>\s*", re.S)
_EQ_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.S)
# <function name="NAME"><param name="KEY">VALUE</param>...</function>
_NAME_FUNC = re.compile(r'<function name="([^"]+)">(.*?)(</function>|\Z)', re.S)
_NAME_PARAM = re.compile(r'<param name="([^"]+)">(.*?)</param>', re.S)
_CDATA = re.compile(r"\A\s*<!\[CDATA\[(.*)\]\]>\s*\Z", re.S)


def _types(tools: list[dict] | None, name: str) -> dict[str, str]:
    """Declared JSON-schema type of each parameter of the named tool."""
    for tool in tools or []:
        fn = tool.get("function", tool)
        if fn.get("name") == name:
            props = (fn.get("parameters") or {}).get("properties") or {}
            return {k: v.get("type", "") for k, v in props.items() if isinstance(v, dict)}
    return {}


def _value(text: str, declared: str):
    """XML carries every value as text. A declared string stays text; anything else is read as JSON."""
    cdata = _CDATA.match(text)
    text = cdata.group(1) if cdata else text.strip()
    if declared == "string":
        return text
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return text


def _arguments(pairs: list[tuple[str, str]], types: dict[str, str]) -> dict:
    return {key: _value(raw, types.get(key, "")) for key, raw in pairs}


def parse_json_tags(raw: str, tools: list[dict] | None = None) -> tuple[list[ToolCall], bool]:
    return parse_tool_calls(raw)


def parse_function_equals(raw: str, tools: list[dict] | None = None) -> tuple[list[ToolCall], bool]:
    calls, malformed = [], False
    for body, closed in _EQ_CALL.findall(raw):
        func = _EQ_FUNC.fullmatch(body) if closed else None
        if func is None:
            malformed = True
            continue
        name = func.group(1)
        calls.append(ToolCall(name, _arguments(_EQ_PARAM.findall(func.group(2)), _types(tools, name))))
    return calls, malformed


def parse_function_name(raw: str, tools: list[dict] | None = None) -> tuple[list[ToolCall], bool]:
    calls, malformed = [], False
    for name, body, closed in _NAME_FUNC.findall(raw):
        if not closed:
            malformed = True
            continue
        calls.append(ToolCall(name, _arguments(_NAME_PARAM.findall(body), _types(tools, name))))
    return calls, malformed


PARSERS = {
    "json-tags": parse_json_tags,
    "function-equals": parse_function_equals,
    "function-name": parse_function_name,
}


def detect_format(chat_template: str | None) -> str:
    """Which format a model was taught, read from the instructions in its own chat template."""
    template = chat_template or ""
    if "<function=" in template:
        return "function-equals"
    if "<function name=" in template:
        return "function-name"
    return "json-tags"
