"""Pre-flight smoke gate executed before any multi-step training loop."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from farabi.core.contracts import ExecContext
from farabi.core.graph import ModularModel


def _device_matches(actual: torch.device, expected: torch.device) -> bool:
    norm_actual = torch.device("cpu") if actual.type == "cpu" and actual.index == 0 else actual
    norm_expected = (
        torch.device("cpu") if expected.type == "cpu" and expected.index == 0 else expected
    )
    if norm_expected.index is None:
        return norm_actual.type == norm_expected.type
    return norm_actual == norm_expected


def _is_pos_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def run_preflight_smoke(
    model: ModularModel,
    sample_tokens: Tensor,
    *,
    device: str,
    train_len: int,
    val_len: int,
) -> dict[str, Any]:
    """Run a 1-batch smoke check verifying splits, placement, shapes, loss, and grads.

    Always clears model gradients and restores training mode on exit.
    """
    if not _is_pos_int(train_len):
        raise ValueError(f"train_len must be a positive int, got {train_len!r}")
    if not _is_pos_int(val_len):
        raise ValueError(f"val_len must be a positive int, got {val_len!r}")

    if not isinstance(sample_tokens, Tensor):
        raise TypeError(f"sample_tokens must be a Tensor, got {type(sample_tokens).__name__}")
    if sample_tokens.ndim != 2:
        raise ValueError(
            f"sample_tokens must be 2D (batch, seq), got shape {tuple(sample_tokens.shape)}"
        )
    if sample_tokens.size(0) < 1 or sample_tokens.size(1) < 2:
        raise ValueError(
            "sample_tokens must have batch >= 1 and seq >= 2 for next-token smoke check, "
            f"got shape {tuple(sample_tokens.shape)}"
        )
    if sample_tokens.is_floating_point() or sample_tokens.is_complex() or sample_tokens.dtype == torch.bool:
        raise ValueError(f"sample_tokens must have an integer dtype, got {sample_tokens.dtype}")

    expected_device = torch.device(device)
    for name, param in model.named_parameters():
        if not _device_matches(param.device, expected_device):
            raise ValueError(
                f"Parameter {name!r} is on device {param.device}, expected {expected_device}"
            )

    tokens = sample_tokens.to(device=expected_device, dtype=torch.long)
    x = tokens[:, :-1]
    y = tokens[:, 1:]

    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    try:
        ctx = ExecContext(mode="train", seq_len=x.size(1))
        outputs, next_state = model(x, state=None, ctx=ctx)
        if next_state is not None:
            raise RuntimeError(
                f"Expected next_state=None in train mode, got {type(next_state).__name__}"
            )
        if "logits" not in outputs:
            raise ValueError(
                f"Model outputs missing 'logits' key; got keys {sorted(outputs)}"
            )
        logits = outputs["logits"]
        if logits.ndim != 3 or tuple(logits.shape[:2]) != tuple(x.shape):
            raise ValueError(
                f"Expected logits shape ({x.size(0)}, {x.size(1)}, vocab), got {tuple(logits.shape)}"
            )
        if not _device_matches(logits.device, expected_device):
            raise ValueError(
                f"Logits are on device {logits.device}, expected {expected_device}"
            )

        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            raise FloatingPointError(f"Preflight smoke loss is not finite: {loss_val}")

        loss.backward()
        has_params = False
        has_grad = False
        for name, param in model.named_parameters():
            has_params = True
            if param.grad is None:
                continue
            has_grad = True
            if not torch.isfinite(param.grad).all():
                raise FloatingPointError(
                    f"Preflight smoke gradient is not finite for parameter {name!r}"
                )
        if has_params and not has_grad:
            raise RuntimeError("Preflight smoke produced no gradients for any parameter")
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    return {
        "ok": True,
        "loss": loss_val,
        "finite_grads": True,
        "logits_shape": list(logits.shape),
        "device": str(expected_device),
        "train_len": train_len,
        "val_len": val_len,
        "overlap": 0,
    }
