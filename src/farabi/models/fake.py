"""A scripted Generator for tests: replays raw outputs through the real parser."""

import time

from farabi.eval.types import GenResult, parse_tool_calls

__all__ = ["FakeGenerator", "parse_tool_calls"]


class FakeGenerator:
    name = "fake"

    def __init__(self, script: list[str]) -> None:
        self._script = list(script)
        self._next = 0

    def generate(
        self, messages: list[dict], tools: list[dict] | None, max_new_tokens: int, seed: int
    ) -> GenResult:
        """The next scripted output. Raises IndexError once the script is used up."""
        start = time.perf_counter()
        raw = self._script[self._next]
        self._next += 1
        calls, malformed = parse_tool_calls(raw)
        return GenResult(raw, calls, malformed, len(raw.split()), time.perf_counter() - start)
