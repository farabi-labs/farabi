"""Stateless pre-norm residual sparse top-k ReLU MLP channel mixer."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class SparseTopKMLP(nn.Module):
    """Pre-norm residual ReLU MLP retaining only top-k neurons per token.

    For each token, only the ``k = max(1, int(round(hidden * active_fraction)))``
    largest ReLU intermediate activations are kept; all remaining activations are
    zeroed. The observed fraction of zeroed activations is stored on
    ``self.last_sparsity`` after each forward pass.
    """

    def __init__(
        self,
        d_model: int,
        expansion: int = 4,
        active_fraction: float = 0.25,
    ) -> None:
        super().__init__()
        if not _is_positive_int(d_model):
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        if not _is_positive_int(expansion):
            raise ValueError(f"expansion must be a positive int, got {expansion!r}")
        if (
            isinstance(active_fraction, bool)
            or not isinstance(active_fraction, (int, float))
            or not math.isfinite(active_fraction)
            or not (0.0 < float(active_fraction) <= 1.0)
        ):
            raise ValueError(
                f"active_fraction must be a finite number in (0, 1], got {active_fraction!r}"
            )

        self.d_model = d_model
        self.expansion = expansion
        self.active_fraction = float(active_fraction)
        self.hidden_dim = d_model * expansion
        self.k = max(1, int(round(self.hidden_dim * self.active_fraction)))

        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, d_model)
        self.last_sparsity: float = 0.0

    def forward(
        self,
        x: Tensor,
        state: None,
        ctx: ExecContext,
    ) -> tuple[Tensor, None]:
        del state, ctx  # Stateless channel mixer.
        h = self.norm(x)
        act = F.relu(self.fc1(h))
        if act.numel() == 0:
            self.last_sparsity = 0.0
            return x + self.fc2(act), None

        topk_vals, topk_idx = torch.topk(act, k=self.k, dim=-1)
        sparse_act = torch.zeros_like(act).scatter(-1, topk_idx, topk_vals)
        with torch.no_grad():
            self.last_sparsity = float((sparse_act == 0).float().mean().item())
        return x + self.fc2(sparse_act), None
