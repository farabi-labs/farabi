"""Stateless pre-norm residual dense MLP channel mixer (GELU or SwiGLU)."""

from __future__ import annotations

from typing import Literal

import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext


class DenseMLP(nn.Module):
    """Pre-norm residual dense MLP supporting GELU and SwiGLU activations."""

    def __init__(
        self,
        d_model: int,
        expansion: int = 4,
        activation: Literal["gelu", "swiglu"] = "gelu",
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if expansion <= 0:
            raise ValueError(f"expansion must be positive, got {expansion}")
        if activation not in ("gelu", "swiglu"):
            raise ValueError(f"Unsupported activation {activation!r}; expected 'gelu' or 'swiglu'")

        self.d_model = d_model
        self.expansion = expansion
        self.activation = activation
        hidden_dim = d_model * expansion

        self.norm = nn.LayerNorm(d_model)
        if activation == "gelu":
            self.fc1 = nn.Linear(d_model, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, d_model)
        else:
            self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
            self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
            self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(
        self,
        x: Tensor,
        state: None,
        ctx: ExecContext,
    ) -> tuple[Tensor, None]:
        del state, ctx  # Stateless channel mixer.
        h = self.norm(x)
        if self.activation == "gelu":
            out = self.fc2(F.gelu(self.fc1(h)))
        else:
            out = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return x + out, None
