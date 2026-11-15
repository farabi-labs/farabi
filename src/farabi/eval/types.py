"""The one interface every model is reached through, and the tool-call parser all models share."""

import json
from dataclasses import dataclass
from typing import Protocol

DEFAULT_TAGS = ("<tool_call>", "</tool_call>")


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class GenResult:
    text: str
    tool_calls: list[ToolCall]
    malformed: bool
    n_tokens: int
    seconds: float


class Generator(Protocol):
    name: str

    def generate(
        self, messages: list[dict], tools: list[dict] | None, max_new_tokens: int, seed: int
    ) -> GenResult: ...


class ModelLoadError(Exception):
    """A model could not be loaded (out of memory, missing weights). str() is the reason."""


def parse_tool_calls(
    raw: str, open_tag: str = DEFAULT_TAGS[0], close_tag: str = DEFAULT_TAGS[1]
) -> tuple[list[ToolCall], bool]:
    """Every well-formed call between the tags, and whether any tagged call was malformed.

    A call is well formed when its body is a JSON object with a string "name" and a
    dict "arguments". An open tag with no close tag is malformed. Never raises.
    """
    calls: list[ToolCall] = []
    malformed = False
    for chunk in raw.split(open_tag)[1:]:
        body, closed, _ = chunk.partition(close_tag)
        call = _to_call(body) if closed else None
        if call is None:
            malformed = True
        else:
            calls.append(call)
    return calls, malformed


def _to_call(body: str) -> ToolCall | None:
    try:
        obj = json.loads(body)
    except (ValueError, RecursionError):  # JSONDecodeError, too-long integers, too-deep nesting
        return None
    if not isinstance(obj, dict):
        return None
    name, arguments = obj.get("name"), obj.get("arguments")
    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
        return None
    return ToolCall(name, arguments)
