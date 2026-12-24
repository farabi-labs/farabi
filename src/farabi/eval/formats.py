"""Tool-call formats. Each model family writes calls its own way; all parse to the same ToolCall.

A parser takes the raw model text and the tool schemas, and returns (calls, malformed), like
farabi.eval.types.parse_tool_calls. None of them raises on bad model output.
"""

import ast
import functools
import json
import re

from farabi.eval.types import ToolCall, parse_tool_calls

PARSER_MODES = ("strict-v1", "xml-pylit-v1")

# <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>
_EQ_CALL = re.compile(r"<tool_call>(.*?)(</tool_call>|\Z)", re.S)
_EQ_FUNC = re.compile(r"\s*<function=([^>\s]+)>(.*)</function>\s*", re.S)
_EQ_HEADER = re.compile(r"<parameter=([^>\s]+)>")
_EQ_OPEN = re.compile(r"<parameter=", re.I)
# <function name="NAME"><param name="KEY">VALUE</param>...</function>
_NAME_FUNC = re.compile(r'<function name="([^"]+)">(.*?)(</function>|\Z)', re.S)
_NAME_HEADER = re.compile(r'<param name="([^"]+)">')
_NAME_OPEN = re.compile(r"<param\b", re.I)
_CDATA = re.compile(r"\A\s*<!\[CDATA\[(.*)\]\]>\s*\Z", re.S)


def _validate_mode(mode: str) -> None:
    if mode not in PARSER_MODES:
        raise ValueError(f"unknown parser mode {mode!r}; expected {PARSER_MODES}")


def _types(tools: list[dict] | None, name: str) -> dict[str, str]:
    """Declared JSON-schema type of each parameter of the named tool."""
    for tool in tools or []:
        fn = tool.get("function", tool)
        if fn.get("name") == name:
            props = (fn.get("parameters") or {}).get("properties") or {}
            return {k: v.get("type", "") for k, v in props.items() if isinstance(v, dict)}
    return {}


def _value(text: str, declared: str, mode: str):
    """XML carries every value as text. A declared string stays text; anything else is read as JSON."""
    cdata = _CDATA.match(text)
    text = cdata.group(1) if cdata else text.strip()
    if declared == "string":
        return text
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        pass
    if mode == "xml-pylit-v1":
        try:  # opt-in fallback for models that write Python literals: True, None, ['a', 'b'], {'k': 1}
            return ast.literal_eval(text)
        except (ValueError, SyntaxError, RecursionError, MemoryError):
            pass
    return text


def _extract_params(
    body: str, open_header: re.Pattern[str], close_tag: str, nested_open: re.Pattern[str]
) -> list[tuple[str, str]] | None:
    """Extract parameter pairs respecting CDATA, failing on unclosed or nested tags."""
    pairs: list[tuple[str, str]] = []
    seen = set()
    pos = 0
    length = len(body)
    while pos < length:
        if body[pos].isspace():
            pos += 1
            continue
        match = open_header.match(body, pos)
        if match is None:
            return None
        key = match.group(1)
        if key in seen:
            return None
        seen.add(key)
        val_start = match.end()
        ws_pos = val_start
        while ws_pos < length and body[ws_pos].isspace():
            ws_pos += 1
        if body.startswith("<![CDATA[", ws_pos):
            cdata_end = body.find("]]>", ws_pos + 9)
            if cdata_end == -1:
                return None
            after_cdata = cdata_end + 3
            while after_cdata < length and body[after_cdata].isspace():
                after_cdata += 1
            if not body.startswith(close_tag, after_cdata):
                return None
            raw = body[ws_pos : cdata_end + 3]
            pos = after_cdata + len(close_tag)
        else:
            close_idx = body.find(close_tag, val_start)
            if close_idx == -1:
                return None
            raw = body[val_start:close_idx]
            if nested_open.search(raw):
                return None
            pos = close_idx + len(close_tag)
        pairs.append((key, raw))
    return pairs


def _arguments(pairs: list[tuple[str, str]], types: dict[str, str], mode: str) -> dict:
    return {key: _value(raw, types.get(key, ""), mode) for key, raw in pairs}


def parse_json_tags(
    raw: str, tools: list[dict] | None = None, *, mode: str = "strict-v1"
) -> tuple[list[ToolCall], bool]:
    _validate_mode(mode)
    return parse_tool_calls(raw)


def parse_function_equals(
    raw: str, tools: list[dict] | None = None, *, mode: str = "strict-v1"
) -> tuple[list[ToolCall], bool]:
    _validate_mode(mode)
    calls, malformed = [], False
    for body, closed in _EQ_CALL.findall(raw):
        func = _EQ_FUNC.fullmatch(body) if closed else None
        if func is None:
            malformed = True
            continue
        name = func.group(1)
        pairs = _extract_params(func.group(2), _EQ_HEADER, "</parameter>", _EQ_OPEN)
        if pairs is None:
            malformed = True
            continue
        calls.append(ToolCall(name, _arguments(pairs, _types(tools, name), mode)))
    return calls, malformed


def parse_function_name(
    raw: str, tools: list[dict] | None = None, *, mode: str = "strict-v1"
) -> tuple[list[ToolCall], bool]:
    _validate_mode(mode)
    matches = _NAME_FUNC.findall(raw)
    malformed = len(matches) != len(re.findall(r"<function\b", raw))
    calls = []
    for name, body, closed in matches:
        if not closed:
            malformed = True
            continue
        pairs = _extract_params(body, _NAME_HEADER, "</param>", _NAME_OPEN)
        if pairs is None:
            malformed = True
            continue
        calls.append(ToolCall(name, _arguments(pairs, _types(tools, name), mode)))
    return calls, malformed


PARSERS = {
    "json-tags": parse_json_tags,
    "function-equals": parse_function_equals,
    "function-name": parse_function_name,
}


def get_parser(fmt: str, mode: str = "strict-v1"):
    """Return a `(raw, tools) -> (calls, malformed)` parser callable bound to `mode`."""
    _validate_mode(mode)
    return functools.partial(PARSERS[fmt], mode=mode)


def detect_format(chat_template: str | None) -> str:
    """Which format a model was taught, read from the instructions in its own chat template."""
    template = chat_template or ""
    if "<function=" in template:
        return "function-equals"
    if "<function name=" in template:
        return "function-name"
    return "json-tags"
