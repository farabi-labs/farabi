"""Dual-mode pre-norm causal sliding-window GQA attention with sink tokens (O(W) state)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext

SlidingKVCache = tuple[Tensor, Tensor, int]


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class SlidingWindowAttention(nn.Module):
    """Pre-norm residual causal GQA keeping initial sink tokens plus a rolling window.

    Every query at absolute position ``i`` attends to keys at position ``j`` iff::

        j <= i and (j < sink_tokens or (i - j) < window_size)

    The carried decode state is ``(k_cache, v_cache, total_seen)`` where
    ``k_cache`` and ``v_cache`` hold at most ``sink_tokens + window_size`` entries
    (the first ``min(total_seen, sink_tokens)`` pinned sink entries followed by
    the most recent ``min(max(total_seen - sink_tokens, 0), window_size)`` entries).
    Tracking ``total_seen`` allows exact reconstruction of every cached key's true
    position, giving exact parity across full, single-token, and arbitrary chunked
    decoding.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        window_size: int = 128,
        sink_tokens: int = 4,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if not _is_positive_int(d_model):
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        if not _is_positive_int(n_heads):
            raise ValueError(f"n_heads must be a positive int, got {n_heads!r}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if not _is_positive_int(kv_heads):
            raise ValueError(f"n_kv_heads must be a positive int, got {kv_heads!r}")
        if n_heads % kv_heads != 0:
            raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={kv_heads}")
        if not _is_positive_int(window_size):
            raise ValueError(f"window_size must be a positive int, got {window_size!r}")
        if not _is_non_negative_int(sink_tokens):
            raise ValueError(f"sink_tokens must be a non-negative int, got {sink_tokens!r}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // kv_heads
        self.window_size = window_size
        self.sink_tokens = sink_tokens
        self.max_cache_tokens = sink_tokens + window_size

        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=bias)

    def _evict_kv(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        if k.size(2) <= self.max_cache_tokens:
            return k, v
        if self.sink_tokens == 0:
            return (
                k[:, :, -self.window_size :, :].contiguous(),
                v[:, :, -self.window_size :, :].contiguous(),
            )
        k_next = torch.cat(
            [k[:, :, : self.sink_tokens, :], k[:, :, -self.window_size :, :]], dim=2
        )
        v_next = torch.cat(
            [v[:, :, : self.sink_tokens, :], v[:, :, -self.window_size :, :]], dim=2
        )
        return k_next, v_next

    def _cache_positions(
        self,
        past_len: int,
        past_seen: int,
        q_len: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        q_pos = torch.arange(past_seen, past_seen + q_len, device=device, dtype=torch.long)
        if past_len == 0:
            return q_pos, q_pos

        if past_len == past_seen:
            past_pos = torch.arange(0, past_seen, device=device, dtype=torch.long)
        else:
            sink_len = min(past_seen, self.sink_tokens)
            win_len = past_len - sink_len
            if sink_len > 0:
                sink_pos = torch.arange(0, sink_len, device=device, dtype=torch.long)
                win_pos = torch.arange(
                    past_seen - win_len, past_seen, device=device, dtype=torch.long
                )
                past_pos = torch.cat([sink_pos, win_pos], dim=0)
            else:
                past_pos = torch.arange(
                    past_seen - win_len, past_seen, device=device, dtype=torch.long
                )
        k_pos = torch.cat([past_pos, q_pos], dim=0)
        return q_pos, k_pos

    def forward(
        self,
        x: Tensor,
        state: SlidingKVCache | None,
        ctx: ExecContext,
    ) -> tuple[Tensor, SlidingKVCache | None]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, T, D), got shape {tuple(x.shape)}")
        if x.size(2) != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {x.size(2)}")
        if not ctx.causal:
            raise ValueError("SlidingWindowAttention only supports causal=True")

        bsz, q_len, _ = x.shape
        h = self.norm(x)

        q = self.q_proj(h).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(h).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(h).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_len = 0
        past_seen = 0
        if state is not None:
            past_k, past_v, past_seen = state
            past_len = past_k.size(2)
            k_all = torch.cat([past_k, k_new], dim=2)
            v_all = torch.cat([past_v, v_new], dim=2)
        else:
            k_all = k_new
            v_all = v_new

        total_seen = past_seen + q_len
        q_pos, k_pos = self._cache_positions(past_len, past_seen, q_len, x.device)
        q_col = q_pos.unsqueeze(1)
        k_row = k_pos.unsqueeze(0)
        attn_mask = (k_row <= q_col) & (
            (k_row < self.sink_tokens) | ((q_col - k_row) < self.window_size)
        )

        if self.n_rep > 1:
            k_attn = k_all.repeat_interleave(self.n_rep, dim=1)
            v_attn = v_all.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn = k_all
            v_attn = v_all

        attn_out = F.scaled_dot_product_attention(
            q, k_attn, v_attn, attn_mask=attn_mask, is_causal=False
        )
        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_heads * self.head_dim)
        )

        next_state: SlidingKVCache | None
        if state is not None or ctx.mode == "decode":
            k_cache, v_cache = self._evict_kv(k_all, v_all)
            next_state = (k_cache, v_cache, total_seen)
        else:
            next_state = None

        return x + self.o_proj(attn_out), next_state
