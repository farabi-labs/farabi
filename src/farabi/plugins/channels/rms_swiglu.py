"""Stateless pre-RMSNorm residual SwiGLU MLP with explicit intermediate_size."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext
from farabi.plugins.norms import RMSNorm, _is_positive_finite, _is_positive_int


class RMSSwiGLUMLP(nn.Module):
    """Pre-RMSNorm residual SwiGLU MLP matching HF Llama/Qwen2 layout (no bias)."""

    def __init__(
        self,
        d_model: int,
        intermediate_size: int,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not _is_positive_int(d_model):
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        if not _is_positive_int(intermediate_size):
            raise ValueError(
                f"intermediate_size must be a positive int, got {intermediate_size!r}"
            )
        if not _is_positive_finite(rms_norm_eps):
            raise ValueError(
                f"rms_norm_eps must be a finite positive number, got {rms_norm_eps!r}"
            )

        self.d_model = d_model
        self.intermediate_size = intermediate_size
        self.rms_norm_eps = float(rms_norm_eps)

        self.norm = RMSNorm(d_model, eps=self.rms_norm_eps)
        self.gate_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(
        self,
        x: Tensor,
        state: None,
        ctx: ExecContext,
    ) -> tuple[Tensor, None]:
        del state, ctx  # Stateless channel mixer.
        h = self.norm(x)
        out = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return x + out, None
