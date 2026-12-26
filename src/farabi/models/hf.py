"""Hugging Face Generator. Precision is named on every load; there is no default."""

import time
from typing import Literal

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from farabi.eval.formats import PARSER_MODES, detect_format, get_parser
from farabi.eval.types import DEFAULT_TAGS, GenResult, ModelLoadError, parse_tool_calls
from farabi.gpu.queue import gpu_slot

__all__ = ["SMOKE_MODEL", "HFGenerator", "ModelLoadError"]

# Apache-2.0, 0.49B parameters, chat template renders tools= and asks for <tool_call> JSON.
# SmolLM2-135M-Instruct was the first choice but its template ignores tools (docs/smoke-model.md).
SMOKE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

Precision = Literal["bf16", "8bit", "4bit"]
# "greedy" always takes the most likely token, so a run repeats exactly. "sample" uses the
# model's own generation_config, seeded. How the distribution is read is Axis C; this is the baseline.
Decoding = Literal["greedy", "sample"]

# Tag pairs seen in chat templates, checked in order; DEFAULT_TAGS when none appear.
TAG_PAIRS = [("<tool_call>", "</tool_call>"), ("<|tool_call_start|>", "<|tool_call_end|>")]


def _load_kwargs(precision: Precision) -> dict:
    if precision == "bf16":
        return {"dtype": torch.bfloat16}
    if precision == "8bit":
        return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True)}
    if precision == "4bit":
        return {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
        }
    raise ValueError(f"precision must be one of bf16, 8bit, 4bit, not {precision!r}")


def tool_tags(chat_template: str | None) -> tuple[str, str]:
    for open_tag, close_tag in TAG_PAIRS:
        if chat_template and open_tag in chat_template and close_tag in chat_template:
            return open_tag, close_tag
    return DEFAULT_TAGS


class HFGenerator:
    def __init__(
        self,
        model_id: str,
        precision: Precision,
        decoding: Decoding = "greedy",
        thinking: bool = False,
        parser_mode: str = "strict-v1",
        local_files_only: bool = False,
    ) -> None:
        kwargs = _load_kwargs(precision)
        if decoding not in ("greedy", "sample"):
            raise ValueError(f"decoding must be greedy or sample, not {decoding!r}")
        if parser_mode not in PARSER_MODES:
            raise ValueError(f"parser_mode must be one of {PARSER_MODES}, not {parser_mode!r}")
        self.decoding = decoding
        self.thinking = thinking
        self.parser_mode = parser_mode
        self.name = f"{model_id}@{precision}" + ("+sample" if decoding == "sample" else "") + (
            "+think" if thinking else ""
        )
        try:
            with gpu_slot(f"load:{self.name}"):
                self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
                # transformers>=5.25 defaults use_kernels=True, ignoring local_files_only and crashing offline on CUDA.
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    device_map="cuda",
                    local_files_only=local_files_only,
                    use_kernels=False,
                    **kwargs,
                )
        except torch.OutOfMemoryError as e:
            raise ModelLoadError(f"{self.name}: CUDA out of memory: {e}") from e
        except OSError as e:
            raise ModelLoadError(f"{self.name}: weights not found: {e}") from e
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            raise ModelLoadError(f"{self.name}: CUDA out of memory: {e}") from e
        self.model.eval()
        self.tags = tool_tags(self.tokenizer.chat_template)
        self.format = detect_format(self.tokenizer.chat_template)
        self._parser = get_parser(self.format, self.parser_mode)

    def generate(
        self, messages: list[dict], tools: list[dict] | None, max_new_tokens: int, seed: int
    ) -> GenResult:
        """Greedy by default; with decoding="sample", the model's own generation_config, seeded."""
        with gpu_slot(f"generate:{self.name}"):
            inputs = self.tokenizer.apply_chat_template(
                messages, tools=tools, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                enable_thinking=self.thinking,  # templates without a thinking switch ignore it
            ).to(self.model.device)
            torch.manual_seed(seed)
            start = time.perf_counter()
            with torch.inference_mode():
                # Greedy must also clear the sampling knobs, or transformers warns that they are unused.
                mode = {"do_sample": True} if self.decoding == "sample" else {
                    "do_sample": False, "num_beams": 1, "temperature": None, "top_p": None, "top_k": None,
                }
                out = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id, **mode
                )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
        new_ids = out[0, inputs["input_ids"].shape[1] :].tolist()
        # Keep special tokens: some families' tool-call tags are special tokens.
        text = _answer(self.tokenizer.decode(_strip_eos(new_ids, self.model.generation_config.eos_token_id)))
        if self.format == "json-tags":
            calls, malformed = parse_tool_calls(text, *self.tags)
        else:
            calls, malformed = self._parser(text, tools)
        return GenResult(text, calls, malformed, len(new_ids), seconds)


def _strip_eos(ids: list[int], eos: int | list[int] | None) -> list[int]:
    stop = set(eos if isinstance(eos, list) else [] if eos is None else [eos])
    end = len(ids)
    while end and ids[end - 1] in stop:
        end -= 1
    return ids[:end]


def _answer(text: str) -> str:
    """The reply without its thinking block. Thinking that never closed left no reply at all."""
    if text.rfind("<think>") > text.rfind("</think>"):
        return ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return text
