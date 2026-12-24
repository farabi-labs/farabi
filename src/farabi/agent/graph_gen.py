"""HF-free greedy KV-cached Generator wrapper over a Farabi ``ModularModel``."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager, nullcontext
from typing import Callable

import torch

from farabi.core.contracts import ExecContext
from farabi.core.graph import ModularModel
from farabi.core.state import CoreState
from farabi.eval.formats import PARSER_MODES, PARSERS, get_parser
from farabi.eval.types import GenResult
from farabi.gpu.queue import gpu_slot


def _model_device(model: ModularModel) -> torch.device:
    for param in model.parameters():
        return param.device
    for buf in model.buffers():
        return buf.device
    return torch.device("cpu")


@contextmanager
def _evaluation_mode(model: ModularModel):
    # Callers may have frozen individual submodules in evaluation mode.
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, mode in modes:
            module.training = mode


class GraphGenerator:
    """Pure-PyTorch greedy KV-cached ``Generator`` over ``ModularModel`` (zero HF imports)."""

    decoding: str = "greedy"
    thinking: bool = False

    def __init__(
        self,
        model: ModularModel,
        *,
        encode: Callable[[str], list[int]],
        decode: Callable[[list[int]], str],
        name: str = "graph-model",
        render_prompt: Callable[[list[dict], list[dict] | None], str] | None = None,
        parser_fmt: str = "json-tags",
        parser_mode: str = "strict-v1",
        eos_token_id: int | None = None,
        max_seq_len: int | None = None,
    ) -> None:
        if parser_fmt not in PARSERS:
            raise ValueError(
                f"unknown parser_fmt {parser_fmt!r}; expected one of {tuple(PARSERS)}"
            )
        if parser_mode not in PARSER_MODES:
            raise ValueError(
                f"unknown parser_mode {parser_mode!r}; expected one of {PARSER_MODES}"
            )
        if max_seq_len is not None and max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len!r}")
        self.model = model
        self._render_prompt = render_prompt
        self._encode = encode
        self._decode = decode
        self.name = name
        self.parser_fmt = parser_fmt
        self.parser_mode = parser_mode
        self._parser = get_parser(parser_fmt, parser_mode)
        self.eos_token_id = eos_token_id
        self.max_seq_len = max_seq_len

    def format_prompt(self, messages: list[dict], tools: list[dict] | None) -> str:
        """Render messages and optional tool schemas into a deterministic role-tagged prompt."""
        if self._render_prompt is not None:
            return self._render_prompt(messages, tools)
        parts: list[str] = []
        if tools:
            parts.append(f"<|tools|>\n{json.dumps(tools, separators=(',', ':'))}\n")
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            if role == "tool" and msg.get("name"):
                parts.append(f"<|tool:{msg['name']}|>\n{content}\n")
            else:
                parts.append(f"<|{role}|>\n{content}\n")
        parts.append("<|assistant|>\n")
        return "".join(parts)

    def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        max_new_tokens: int,
        seed: int,
    ) -> GenResult:
        """Run greedy dual-mode decoding using ``CoreState`` and parse tool calls."""
        if max_new_tokens < 1:
            return GenResult("", [], False, 0, 0.0)

        prompt_text = self.format_prompt(messages, tools)
        prompt_ids = list(self._encode(prompt_text))
        if not prompt_ids:
            raise ValueError("encode(prompt) returned an empty token sequence")

        if self.max_seq_len == 1:
            return GenResult("", [], False, 0, 0.0)
        if self.max_seq_len is not None:
            if self.max_seq_len <= len(prompt_ids):
                # Keep the most recent tokens with room for at least 1 generated token.
                keep = max(1, self.max_seq_len - 1)
                prompt_ids = prompt_ids[-keep:]

        device = _model_device(self.model)
        start = time.perf_counter()
        emitted_ids: list[int] = []
        n_tokens = 0

        slot = gpu_slot(self.name) if device.type == "cuda" else nullcontext()
        with slot, _evaluation_mode(self.model), torch.no_grad():
            state = CoreState()
            prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            out, state = self.model(
                prompt_tensor,
                state=state,
                ctx=ExecContext(
                    mode="decode",
                    seq_len=prompt_tensor.size(1),
                    causal=True,
                    logits_to_keep=1,
                ),
            )
            next_id = int(torch.argmax(out["logits"][:, -1, :], dim=-1).item())

            while n_tokens < max_new_tokens:
                n_tokens += 1
                if self.eos_token_id is not None and next_id == self.eos_token_id:
                    break
                emitted_ids.append(next_id)
                if n_tokens >= max_new_tokens:
                    break
                if (
                    self.max_seq_len is not None
                    and len(prompt_ids) + len(emitted_ids) >= self.max_seq_len
                ):
                    break
                step_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
                out, state = self.model(
                    step_tensor,
                    state=state,
                    ctx=ExecContext(
                        mode="decode",
                        seq_len=1,
                        causal=True,
                        logits_to_keep=1,
                    ),
                )
                next_id = int(torch.argmax(out["logits"][:, -1, :], dim=-1).item())

        elapsed = time.perf_counter() - start
        text = self._decode(emitted_ids)
        calls, malformed = self._parser(text, tools)
        return GenResult(
            text=text,
            tool_calls=calls,
            malformed=malformed,
            n_tokens=n_tokens,
            seconds=elapsed,
        )
