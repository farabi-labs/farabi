"""Language modeling readout head with final RMSNorm and logits_to_keep."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext
from farabi.plugins.norms import RMSNorm, _is_positive_finite, _is_positive_int


class RMSLMHead(nn.Module):
    """Final RMSNorm + linear projection producing ``{"logits": Tensor}``."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        rms_norm_eps: float = 1e-6,
        tied_weight: nn.Parameter | None = None,
    ) -> None:
        super().__init__()
        if not _is_positive_int(d_model):
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        if not _is_positive_int(vocab_size):
            raise ValueError(f"vocab_size must be a positive int, got {vocab_size!r}")
        if not _is_positive_finite(rms_norm_eps):
            raise ValueError(
                f"rms_norm_eps must be a finite positive number, got {rms_norm_eps!r}"
            )

        self.d_model = d_model
        self.vocab_size = vocab_size
        self.rms_norm_eps = float(rms_norm_eps)
        self.norm = RMSNorm(d_model, eps=self.rms_norm_eps)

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
            if not _is_positive_int(ctx.logits_to_keep):
                raise ValueError(
                    f"ctx.logits_to_keep must be a positive int, got {ctx.logits_to_keep!r}"
                )
            x = x[:, -ctx.logits_to_keep :, :]

        h = self.norm(x)
        logits = F.linear(h, self.weight)
        return {"logits": logits}, None
