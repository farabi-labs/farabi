"""Minimal graph-agnostic tool-use agent loop emitting schema-v1 JSONL events."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from farabi.core.events import EventEmitter
from farabi.eval.types import Generator

DEFAULT_SYSTEM_PROMPT = (
    "You are an agent working in a sandboxed directory. Use the tools to complete the task. "
    "Call tools as needed; when finished, reply with your final answer and no tool call."
)
MALFORMED_REPLY = (
    "ERROR: malformed tool call (the call must be JSON with a string name and an arguments object)"
)


@dataclass
class AgentConfig:
    """Runtime configuration for one local agent rollout."""

    max_steps: int = 12
    max_new_tokens: int = 512
    seed: int = 0
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


@dataclass
class AgentRunResult:
    """Outcome summary returned by ``run_agent``."""

    final_answer: str | None
    success: bool | None
    steps: int
    malformed_calls: int
    seconds: float
    turns: list[dict[str, Any]] = field(default_factory=list)


def _serialize_calls(calls: list[Any]) -> list[dict[str, Any]]:
    return [{"name": call.name, "arguments": call.arguments} for call in calls]


def run_agent(
    gen: Generator,
    sandbox: Any,
    prompt: str,
    *,
    cfg: AgentConfig | None = None,
    checker: Callable[[Any, str], bool] | None = None,
    events_path: Path | None = None,
) -> AgentRunResult:
    """Run ``gen`` against any sandbox exposing ``schemas()``, ``invalid(call)``, and ``call(call)``.

    Emits ``agent_started``, ``agent_turn``, and ``agent_finished`` events using
    ``farabi.core.events.EventEmitter`` (schema v1) when ``events_path`` is provided.
    """
    config = cfg if cfg is not None else AgentConfig()
    if config.max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {config.max_steps!r}")
    if config.max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {config.max_new_tokens!r}")

    emitter = EventEmitter(events_path) if events_path is not None else None
    sandbox_profile = getattr(sandbox, "profile", type(sandbox).__name__)
    if emitter is not None:
        emitter.emit(
            "agent_started",
            {
                "model": gen.name,
                "sandbox_profile": sandbox_profile,
                "max_steps": config.max_steps,
                "max_new_tokens": config.max_new_tokens,
                "seed": config.seed,
            },
        )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": config.system_prompt},
        {"role": "user", "content": prompt},
    ]
    tools = sandbox.schemas()
    turns: list[dict[str, Any]] = []
    malformed_calls = 0
    answer: str | None = None
    steps = 0
    start = time.perf_counter()

    while steps < config.max_steps and answer is None:
        steps += 1
        result = gen.generate(messages, tools, config.max_new_tokens, config.seed)
        messages.append({"role": "assistant", "content": result.text})
        tool_results: list[dict[str, Any]] = []
        turn_malformed = bool(result.malformed)

        if not result.tool_calls and not result.malformed:
            answer = result.text if result.text.strip() else None
        else:
            if result.malformed:
                malformed_calls += 1
                messages.append({"role": "tool", "name": "error", "content": MALFORMED_REPLY})
                tool_results.append(
                    {"name": "error", "content": MALFORMED_REPLY, "is_error": True}
                )
            for call in result.tool_calls:
                bad = sandbox.invalid(call)
                if bad is not None:
                    malformed_calls += 1
                    turn_malformed = True
                    reply = bad
                    is_error = True
                else:
                    reply = sandbox.call(call)
                    is_error = reply.startswith("ERROR:")
                messages.append({"role": "tool", "name": call.name, "content": reply})
                tool_results.append(
                    {"name": call.name, "content": reply, "is_error": is_error}
                )

        turn_record = {
            "step": steps,
            "raw_text": result.text,
            "tool_calls": _serialize_calls(result.tool_calls),
            "tool_results": tool_results,
            "malformed": turn_malformed,
            "n_tokens": result.n_tokens,
            "seconds": result.seconds,
        }
        turns.append(turn_record)
        if emitter is not None:
            emitter.emit("agent_turn", turn_record)
        if not result.tool_calls and not result.malformed and answer is None:
            break

    elapsed = time.perf_counter() - start
    if answer is None:
        success: bool | None = False
    elif checker is not None:
        success = bool(checker(sandbox, answer))
    else:
        success = None

    if emitter is not None:
        emitter.emit(
            "agent_finished",
            {
                "steps": steps,
                "malformed_calls": malformed_calls,
                "success": success,
                "seconds": elapsed,
                "has_final_answer": answer is not None,
            },
        )

    return AgentRunResult(
        final_answer=answer,
        success=success,
        steps=steps,
        malformed_calls=malformed_calls,
        seconds=elapsed,
        turns=turns,
    )
