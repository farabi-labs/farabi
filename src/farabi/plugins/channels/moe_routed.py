"""Stateless pre-norm residual Mixture-of-Experts (MoE) channel mixer."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class _ExpertMLP(nn.Module):
    """Single feed-forward expert without normalization (pre-norm is shared)."""

    def __init__(
        self,
        d_model: int,
        expansion: int,
        activation: Literal["gelu", "swiglu"],
    ) -> None:
        super().__init__()
        self.activation = activation
        hidden_dim = d_model * expansion
        if activation == "gelu":
            self.fc1 = nn.Linear(d_model, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, d_model)
        else:
            self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
            self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
            self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, h: Tensor) -> Tensor:
        if self.activation == "gelu":
            return self.fc2(F.gelu(self.fc1(h)))
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class MoERoutedMLP(nn.Module):
    """Pre-norm residual MoE with linear router and Switch-style load-balance loss.

    Computes ``softmax`` over the selected top-``k`` router logits per token and
    stores the Switch-style auxiliary load-balance loss
    ``n_experts * sum(importance * load)`` on ``self.last_aux_loss``.

    ``self.last_aux_loss`` is assigned cleanly on each forward pass (and cleared
    after collection by ``ModularModel.forward``). If a looped depth schedule
    invokes the same ``MoERoutedMLP`` instance multiple times within one model
    forward, that schedule should capture or accumulate ``last_aux_loss`` per
    step before the next invocation.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 4,
        top_k: int = 2,
        expert_expansion: int = 2,
        activation: Literal["gelu", "swiglu"] = "swiglu",
    ) -> None:
        super().__init__()
        if not _is_positive_int(d_model):
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        if not _is_positive_int(n_experts):
            raise ValueError(f"n_experts must be a positive int, got {n_experts!r}")
        if not _is_positive_int(top_k):
            raise ValueError(f"top_k must be a positive int, got {top_k!r}")
        if top_k > n_experts:
            raise ValueError(f"top_k ({top_k}) cannot exceed n_experts ({n_experts})")
        if not _is_positive_int(expert_expansion):
            raise ValueError(
                f"expert_expansion must be a positive int, got {expert_expansion!r}"
            )
        if activation not in ("gelu", "swiglu"):
            raise ValueError(
                f"Unsupported activation {activation!r}; expected 'gelu' or 'swiglu'"
            )

        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.expert_expansion = expert_expansion
        self.activation = activation

        self.norm = nn.LayerNorm(d_model)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(
            [_ExpertMLP(d_model, expert_expansion, activation) for _ in range(n_experts)]
        )
        self.last_aux_loss: Tensor | None = None

    def forward(
        self,
        x: Tensor,
        state: None,
        ctx: ExecContext,
    ) -> tuple[Tensor, None]:
        del state, ctx  # Stateless channel mixer.
        orig_shape = x.shape
        h = self.norm(x)
        h_flat = h.reshape(-1, self.d_model)
        router_logits = self.router(h_flat)

        if h_flat.size(0) == 0:
            self.last_aux_loss = router_logits.sum().float() * 0.0
            return x + torch.zeros_like(h), None

        # Compute routing probabilities and load-balance loss in fp32 for stability.
        router_logits_f32 = router_logits.float()
        router_probs = F.softmax(router_logits_f32, dim=-1)
        topk_logits, topk_indices = torch.topk(router_logits_f32, k=self.top_k, dim=-1)
        topk_weights = F.softmax(topk_logits, dim=-1)

        importance = router_probs.mean(dim=0)
        load = F.one_hot(topk_indices, num_classes=self.n_experts).float().mean(dim=(0, 1))
        self.last_aux_loss = self.n_experts * torch.sum(importance * load)

        out_flat = torch.zeros_like(h_flat)
        for expert_idx, expert in enumerate(self.experts):
            token_mask = topk_indices == expert_idx
            if not token_mask.any():
                continue
            tok_pos, k_pos = token_mask.nonzero(as_tuple=True)
            expert_out = expert(h_flat[tok_pos])
            weights = topk_weights[tok_pos, k_pos].to(expert_out.dtype).unsqueeze(-1)
            out_flat = out_flat.index_add(0, tok_pos, (expert_out * weights).to(out_flat.dtype))

        return x + out_flat.reshape(orig_shape), None
