"""Mandatory HF-vs-ModularModel logit and incremental-decode parity gate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext
from farabi.core.graph import ModularModel

DEFAULT_PARITY_THRESHOLDS: dict[str, dict[str, float]] = {
    "fp32": {
        "max_abs_diff": 1e-4,
        "decode_max_abs_diff": 1e-4,
        "max_kl": 1e-6,
        "top1_agreement": 1.0,
    },
    # Full-seq bf16 matches HF bit-for-bit (0.0 on Qwen2.5-0.5B); decode_max_abs_diff
    # allows ~4 bf16 ULPs around |logit|<=32 for q_len=1 vs q_len=T kernel accumulation.
    "bf16": {
        "max_abs_diff": 0.25,
        "decode_max_abs_diff": 0.5,
        "max_kl": 1e-2,
        "top1_agreement": 0.99,
    },
}
_REQUIRED_THRESHOLD_KEYS: frozenset[str] = frozenset(
    {"max_abs_diff", "max_kl", "top1_agreement"}
)


@dataclass(frozen=True)
class ParityReport:
    """Numerical parity metrics comparing an HF donor against a ``ModularModel``."""

    passed: bool
    dtype: str
    n_prompts: int
    max_abs_diff: float
    mean_abs_diff: float
    max_kl: float
    top1_agreement: float
    decode_max_abs_diff: float
    decode_top1_agreement: float
    thresholds: dict[str, float]
    per_prompt: list[dict[str, float]]


def _module_device(module: nn.Module) -> torch.device:
    for param in module.parameters():
        return param.device
    for buf in module.buffers():
        return buf.device
    return torch.device("cpu")


def _resolve_thresholds(dtype: str, thresholds: Mapping[str, float] | None) -> dict[str, float]:
    if thresholds is None:
        if dtype not in DEFAULT_PARITY_THRESHOLDS:
            raise ValueError(
                f"No default parity thresholds for dtype {dtype!r}; "
                f"expected one of {sorted(DEFAULT_PARITY_THRESHOLDS)} or pass explicit thresholds"
            )
        return dict(DEFAULT_PARITY_THRESHOLDS[dtype])

    missing = sorted(_REQUIRED_THRESHOLD_KEYS - set(thresholds.keys()))
    if missing:
        raise ValueError(f"Parity thresholds missing required keys {missing}")
    resolved: dict[str, float] = {}
    for key in sorted(_REQUIRED_THRESHOLD_KEYS):
        val = thresholds[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"Parity threshold {key!r} must be a finite number, got {val!r}")
        fval = float(val)
        if fval < 0.0:
            raise ValueError(f"Parity threshold {key!r} must be non-negative, got {val!r}")
        if key == "top1_agreement" and fval > 1.0:
            raise ValueError(
                f"Parity threshold 'top1_agreement' must be in [0.0, 1.0], got {val!r}"
            )
        resolved[key] = fval
    if "decode_max_abs_diff" in thresholds:
        dec_val = thresholds["decode_max_abs_diff"]
        if (
            isinstance(dec_val, bool)
            or not isinstance(dec_val, (int, float))
            or not math.isfinite(dec_val)
            or float(dec_val) < 0.0
        ):
            raise ValueError(
                f"Parity threshold 'decode_max_abs_diff' must be a finite non-negative number, "
                f"got {dec_val!r}"
            )
        resolved["decode_max_abs_diff"] = float(dec_val)
    else:
        resolved["decode_max_abs_diff"] = resolved["max_abs_diff"]
    return resolved


def verify_logit_parity(
    hf_model: nn.Module,
    modular_model: ModularModel,
    token_batches: Sequence[Tensor],
    *,
    dtype: str,
    thresholds: Mapping[str, float] | None = None,
    check_decode: bool = True,
) -> ParityReport:
    """Compare full-sequence and optional prefill+decode logits between HF and ModularModel."""
    if not token_batches:
        raise ValueError("token_batches must not be empty")

    resolved_thresholds = _resolve_thresholds(dtype, thresholds)
    hf_model.eval()
    modular_model.eval()
    hf_device = _module_device(hf_model)
    mod_device = _module_device(modular_model)

    per_prompt: list[dict[str, float]] = []
    max_abs_diff = 0.0
    max_kl = 0.0
    total_abs_sum = 0.0
    total_logit_elems = 0
    total_top1_hits = 0
    total_tokens = 0
    decode_max_abs_diff = 0.0
    decode_top1_hits = 0
    decode_tokens = 0

    with torch.no_grad():
        for idx, tokens in enumerate(token_batches):
            if tokens.ndim != 2 or tokens.size(0) < 1 or tokens.size(1) < 1:
                raise ValueError(
                    f"token_batches[{idx}] must be 2D (B, T) with B, T >= 1, "
                    f"got shape {tuple(tokens.shape)}"
                )
            if check_decode and tokens.size(1) < 2:
                raise ValueError(
                    f"token_batches[{idx}] length {tokens.size(1)} < 2; "
                    "prompt length must be >= 2 when check_decode=True"
                )

            hf_out = hf_model(input_ids=tokens.to(hf_device))
            hf_logits = hf_out.logits
            mod_out, _ = modular_model(
                tokens.to(mod_device),
                None,
                ExecContext(mode="eval", seq_len=tokens.size(1)),
            )
            mod_logits = mod_out["logits"]

            if tuple(hf_logits.shape) != tuple(mod_logits.shape):
                raise ValueError(
                    f"token_batches[{idx}]: logits shape mismatch "
                    f"hf={tuple(hf_logits.shape)} vs modular={tuple(mod_logits.shape)}"
                )
            if not torch.isfinite(hf_logits).all():
                raise ValueError(f"token_batches[{idx}]: HF logits contain non-finite values")
            if not torch.isfinite(mod_logits).all():
                raise ValueError(f"token_batches[{idx}]: ModularModel logits contain non-finite values")

            hf_f32 = hf_logits.detach().to(device="cpu", dtype=torch.float32)
            mod_f32 = mod_logits.detach().to(device="cpu", dtype=torch.float32)

            diff = (hf_f32 - mod_f32).abs()
            p_max_abs = float(diff.max().item())
            p_mean_abs = float(diff.mean().item())

            hf_log_p = F.log_softmax(hf_f32, dim=-1)
            mod_log_p = F.log_softmax(mod_f32, dim=-1)
            hf_p = hf_log_p.exp()
            kl = (hf_p * (hf_log_p - mod_log_p)).sum(dim=-1)
            p_max_kl = float(kl.max().item())
            if not math.isfinite(p_max_kl):
                raise ValueError(f"token_batches[{idx}]: computed KL is non-finite ({p_max_kl})")

            hf_top1 = hf_f32.argmax(dim=-1)
            mod_top1 = mod_f32.argmax(dim=-1)
            p_hits = int((hf_top1 == mod_top1).sum().item())
            p_tokens = int(hf_top1.numel())
            p_top1 = p_hits / p_tokens

            max_abs_diff = max(max_abs_diff, p_max_abs)
            max_kl = max(max_kl, p_max_kl)
            total_abs_sum += float(diff.sum().item())
            total_logit_elems += int(diff.numel())
            total_top1_hits += p_hits
            total_tokens += p_tokens

            p_dec_max_abs = 0.0
            p_dec_top1 = 1.0
            if check_decode:
                prefix = tokens[:, :-1].to(mod_device)
                last_tok = tokens[:, -1:].to(mod_device)
                _, dec_state = modular_model(
                    prefix,
                    None,
                    ExecContext(mode="decode", seq_len=prefix.size(1)),
                )
                dec_out, _ = modular_model(
                    last_tok,
                    dec_state,
                    ExecContext(mode="decode", seq_len=1),
                )
                dec_logits = dec_out["logits"]
                expected_dec_shape = tuple(hf_f32[:, -1:, :].shape)
                if tuple(dec_logits.shape) != expected_dec_shape:
                    raise ValueError(
                        f"token_batches[{idx}]: decode logits shape mismatch "
                        f"got={tuple(dec_logits.shape)} vs expected={expected_dec_shape}"
                    )
                if not torch.isfinite(dec_logits).all():
                    raise ValueError(
                        f"token_batches[{idx}]: decode logits contain non-finite values"
                    )
                dec_f32 = dec_logits.detach().to(device="cpu", dtype=torch.float32)
                hf_last = hf_f32[:, -1:, :]
                p_dec_max_abs = float((hf_last - dec_f32).abs().max().item())
                p_dec_hits = int((hf_last.argmax(dim=-1) == dec_f32.argmax(dim=-1)).sum().item())
                p_dec_count = int(hf_last.size(0))
                p_dec_top1 = p_dec_hits / p_dec_count
                decode_max_abs_diff = max(decode_max_abs_diff, p_dec_max_abs)
                decode_top1_hits += p_dec_hits
                decode_tokens += p_dec_count

            per_prompt.append(
                {
                    "max_abs_diff": p_max_abs,
                    "mean_abs_diff": p_mean_abs,
                    "max_kl": p_max_kl,
                    "top1_agreement": p_top1,
                    "decode_max_abs_diff": p_dec_max_abs,
                    "decode_top1_agreement": p_dec_top1,
                }
            )

    mean_abs_diff = total_abs_sum / total_logit_elems
    top1_agreement = total_top1_hits / total_tokens
    decode_top1_agreement = (decode_top1_hits / decode_tokens) if check_decode else 1.0

    passed = (
        max_abs_diff <= resolved_thresholds["max_abs_diff"]
        and max_kl <= resolved_thresholds["max_kl"]
        and top1_agreement >= resolved_thresholds["top1_agreement"]
        and (
            not check_decode
            or (
                decode_max_abs_diff <= resolved_thresholds["decode_max_abs_diff"]
                and decode_top1_agreement >= resolved_thresholds["top1_agreement"]
            )
        )
    )

    return ParityReport(
        passed=passed,
        dtype=dtype,
        n_prompts=len(token_batches),
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        max_kl=max_kl,
        top1_agreement=top1_agreement,
        decode_max_abs_diff=decode_max_abs_diff,
        decode_top1_agreement=decode_top1_agreement,
        thresholds=resolved_thresholds,
        per_prompt=per_prompt,
    )
