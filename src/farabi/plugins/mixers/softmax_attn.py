"""Dual-mode pre-norm causal softmax self-attention with GQA support."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext

KVCache = tuple[Tensor, Tensor]


class SoftmaxAttention(nn.Module):
    """Pre-norm residual causal self-attention supporting GQA and dual-mode KV state.

    - ``state=None`` in ``train``/``eval`` mode runs parallel attention with no KV retained.
    - ``state=None`` in ``decode`` mode prefills and returns ``(k, v)`` cache.
    - ``state=(past_k, past_v)`` appends keys/values and uses an explicit causal mask
      when ``q_len > 1`` and ``past_len > 0``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {n_heads}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if kv_heads <= 0:
            raise ValueError(f"n_kv_heads must be positive, got {kv_heads}")
        if n_heads % kv_heads != 0:
            raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={kv_heads}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // kv_heads

        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=bias)

    def forward(
        self,
        x: Tensor,
        state: KVCache | None,
        ctx: ExecContext,
    ) -> tuple[Tensor, KVCache | None]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, T, D), got shape {tuple(x.shape)}")

        bsz, q_len, _ = x.shape
        h = self.norm(x)

        q = self.q_proj(h).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_len = 0
        if state is not None:
            past_k, past_v = state
            past_len = past_k.size(2)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        next_state: KVCache | None
        if state is not None or ctx.mode == "decode":
            next_state = (k, v)
        else:
            next_state = None

        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn = k
            v_attn = v

        if not ctx.causal:
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=False)
        elif past_len == 0:
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=True)
        elif q_len == 1:
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=False)
        else:
            kv_len = k_attn.size(2)
            q_pos = torch.arange(past_len, kv_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, kv_len, device=x.device).unsqueeze(0)
            causal_mask = k_pos <= q_pos
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=causal_mask, is_causal=False
            )

        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_heads * self.head_dim)
        )
        return x + self.o_proj(attn_out), next_state
