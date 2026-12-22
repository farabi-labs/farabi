"""Halting / uncertainty readout head mapping hidden states to halt logits and probs."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from farabi.core.contracts import ExecContext


class HaltUncertaintyReadout(nn.Module):
    """LayerNorm + Linear(d_model, 1) readout emitting ``halt_logits`` and ``halt_prob``."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        self.d_model = d_model
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, 1)

    def forward(
        self,
        x: Tensor,
        state: None,
        ctx: ExecContext,
    ) -> tuple[dict[str, Tensor], None]:
        del state, ctx  # Stateless readout.
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, T, D), got shape {tuple(x.shape)}")
        halt_logits = self.proj(self.norm(x))
        halt_prob = torch.sigmoid(halt_logits)
        return {"halt_logits": halt_logits, "halt_prob": halt_prob}, None
