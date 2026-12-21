"""Language modeling readout head with final LayerNorm and logits_to_keep."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext


class LMHead(nn.Module):
    """Final LayerNorm + linear projection producing ``{"logits": Tensor}``."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        tied_weight: nn.Parameter | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")

        self.d_model = d_model
        self.vocab_size = vocab_size
        self.norm = nn.LayerNorm(d_model)

        if tied_weight is not None:
            expected_shape = (vocab_size, d_model)
            if tuple(tied_weight.shape) != expected_shape:
                raise ValueError(
                    f"tied_weight shape {tuple(tied_weight.shape)} does not match "
                    f"expected {expected_shape}"
                )
            self.weight = tied_weight
        else:
            weight = nn.Parameter(torch.empty(vocab_size, d_model))
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
            self.weight = weight

    def forward(
        self,
        x: Tensor,
        state: None,
        ctx: ExecContext,
    ) -> tuple[dict[str, Tensor], None]:
        del state  # Stateless readout.
        if ctx.logits_to_keep is not None:
            if ctx.logits_to_keep <= 0:
                raise ValueError(
                    f"ctx.logits_to_keep must be positive, got {ctx.logits_to_keep}"
                )
            x = x[:, -ctx.logits_to_keep :, :]

        h = self.norm(x)
        logits = F.linear(h, self.weight)
        return {"logits": logits}, None
