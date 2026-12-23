"""Tests for HF-vs-ModularModel logit and incremental-decode parity gate."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from farabi.adapters import (
    DEFAULT_PARITY_THRESHOLDS,
    ParityReport,
    build_llama_like_spec,
    map_llama_like_state_dict,
    verify_logit_parity,
)
from farabi.core.graph import build_model
from farabi.plugins import register_builtin_plugins


def _make_tiny_qwen2_pair(*, rope_theta_override: float | None = None):
    register_builtin_plugins()
    torch.manual_seed(13)
    cfg = Qwen2Config(
        hidden_size=64,
        intermediate_size=172,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        rope_theta=1e6,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    hf_model = Qwen2ForCausalLM(cfg).eval()
    cfg_dict = cfg.to_dict()
    if rope_theta_override is not None:
        cfg_dict["rope_theta"] = rope_theta_override
    spec = build_llama_like_spec(
        cfg_dict,
        graph_id="tiny-qwen2-parity",
        target_profile="tiny-cpu",
        precision="fp32",
        placement="cpu",
    )
    mod_model = build_model(spec, mode="eval")
    mapped = map_llama_like_state_dict(hf_model.state_dict(), spec)
    mod_model.load_state_dict(mapped, strict=False)
    mod_model.eval()
    return hf_model, mod_model


def test_verify_logit_parity_passes_on_transplanted_tiny_qwen2() -> None:
    hf_model, mod_model = _make_tiny_qwen2_pair()
    prompts = [
        torch.randint(0, 128, (1, 7)),
        torch.randint(0, 128, (1, 12)),
    ]
    report = verify_logit_parity(hf_model, mod_model, prompts, dtype="fp32", check_decode=True)
    assert isinstance(report, ParityReport)
    assert report.passed is True
    assert report.dtype == "fp32"
    assert report.n_prompts == 2
    assert report.top1_agreement == 1.0
    assert report.decode_top1_agreement == 1.0
    assert report.max_kl < 1e-6
    assert report.max_abs_diff < 1e-4
    assert report.decode_max_abs_diff < 1e-4
    assert report.thresholds == DEFAULT_PARITY_THRESHOLDS["fp32"]
    assert len(report.per_prompt) == 2

    # Length-1 prompt is accepted when check_decode=False.
    short_report = verify_logit_parity(
        hf_model, mod_model, [torch.randint(0, 128, (1, 1))], dtype="fp32", check_decode=False
    )
    assert short_report.passed is True


def test_verify_logit_parity_fails_on_corrupted_weight_or_wrong_rope() -> None:
    hf_model, mod_model = _make_tiny_qwen2_pair()
    prompts = [torch.randint(0, 128, (1, 9))]

    with torch.no_grad():
        mod_model.nodes["attn_0"].o_proj.weight.add_(0.05)

    corrupted_report = verify_logit_parity(hf_model, mod_model, prompts, dtype="fp32")
    assert corrupted_report.passed is False
    assert corrupted_report.max_abs_diff > DEFAULT_PARITY_THRESHOLDS["fp32"]["max_abs_diff"]
    assert corrupted_report.max_kl > DEFAULT_PARITY_THRESHOLDS["fp32"]["max_kl"]

    hf_model2, wrong_rope_mod = _make_tiny_qwen2_pair(rope_theta_override=10000.0)
    rope_report = verify_logit_parity(hf_model2, wrong_rope_mod, prompts, dtype="fp32")
    assert rope_report.passed is False
    assert rope_report.max_abs_diff > DEFAULT_PARITY_THRESHOLDS["fp32"]["max_abs_diff"]


class _BadLogitModel(nn.Module):
    def __init__(self, value: float, vocab_size: int = 128) -> None:
        super().__init__()
        self._value = value
        self._vocab_size = vocab_size

    def forward(self, input_ids: torch.Tensor):
        logits = torch.full(
            (input_ids.size(0), input_ids.size(1), self._vocab_size),
            self._value,
            dtype=torch.float32,
        )
        return type("Out", (), {"logits": logits})()


def test_verify_logit_parity_rejects_nan_logits_and_empty_prompts() -> None:
    hf_model, mod_model = _make_tiny_qwen2_pair()

    with pytest.raises(ValueError, match="empty"):
        verify_logit_parity(hf_model, mod_model, [], dtype="fp32")

    with pytest.raises(ValueError, match="length"):
        verify_logit_parity(
            hf_model, mod_model, [torch.randint(0, 128, (1, 1))], dtype="fp32", check_decode=True
        )

    with pytest.raises(ValueError, match="finite"):
        verify_logit_parity(
            _BadLogitModel(float("nan")),
            mod_model,
            [torch.randint(0, 128, (1, 4))],
            dtype="fp32",
        )

    with pytest.raises(ValueError, match="shape"):
        verify_logit_parity(
            _BadLogitModel(0.0, vocab_size=64),
            mod_model,
            [torch.randint(0, 128, (1, 4))],
            dtype="fp32",
        )

    for bad_thresholds, match in (
        ({"max_abs_diff": -0.1, "max_kl": 1e-6, "top1_agreement": 1.0}, "non-negative"),
        ({"max_abs_diff": 1e-4, "max_kl": -1e-6, "top1_agreement": 1.0}, "non-negative"),
        ({"max_abs_diff": 1e-4, "max_kl": 1e-6, "top1_agreement": 1.5}, "top1_agreement"),
        ({"max_abs_diff": 1e-4, "max_kl": 1e-6, "top1_agreement": -0.1}, "non-negative"),
        ({"max_abs_diff": 1e-4, "decode_max_abs_diff": -0.1, "max_kl": 1e-6, "top1_agreement": 1.0}, "decode_max_abs_diff"),
    ):
        with pytest.raises(ValueError, match=match):
            verify_logit_parity(
                hf_model,
                mod_model,
                [torch.randint(0, 128, (1, 4))],
                dtype="fp32",
                thresholds=bad_thresholds,
            )

    from farabi.adapters import DEFAULT_PARITY_THRESHOLDS

    assert DEFAULT_PARITY_THRESHOLDS["bf16"]["max_abs_diff"] == 0.25
    assert DEFAULT_PARITY_THRESHOLDS["bf16"]["decode_max_abs_diff"] == 0.5
    assert DEFAULT_PARITY_THRESHOLDS["fp32"]["decode_max_abs_diff"] == 1e-4
