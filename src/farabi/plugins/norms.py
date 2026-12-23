"""Pure-PyTorch RMSNorm matching Hugging Face Llama/Qwen2 fp32 variance semantics."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_positive_finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and float(value) > 0.0
    except OverflowError:
        return False


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computing variance strictly in fp32."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        if not _is_positive_int(d_model):
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        if not _is_positive_finite(eps):
            raise ValueError(f"eps must be a finite positive number, got {eps!r}")
        self.d_model = d_model
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        variance = x_fp32.pow(2).mean(-1, keepdim=True)
        x_normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return self.weight.to(input_dtype) * x_normed.to(input_dtype)

    def extra_repr(self) -> str:
        return f"{self.d_model}, eps={self.eps}"
