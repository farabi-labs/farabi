"""Dual-mode pre-RMSNorm causal self-attention with HF rotate_half RoPE and GQA."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext
from farabi.plugins.norms import RMSNorm, _is_positive_finite, _is_positive_int

KVCache = tuple[Tensor, Tensor]


def _rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor]:
    # q, k: (B, H, T, D); cos, sin: (T, D) -> (1, 1, T, D)
    cos_u = cos.unsqueeze(0).unsqueeze(0)
    sin_u = sin.unsqueeze(0).unsqueeze(0)
    q_embed = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_embed = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_embed, k_embed


class RoPEAttention(nn.Module):
    """Pre-RMSNorm residual causal GQA attention matching HF Llama/Qwen2 RoPE.

    Computes ``inv_freq``, ``cos``, and ``sin`` on demand in ``fp32`` (no
    persistent buffers) and applies rotary embeddings at positions
    ``[past_len, past_len + q_len)`` before appending keys to the KV cache.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        head_dim: int | None = None,
        qkv_bias: bool = False,
        o_bias: bool = False,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not _is_positive_int(d_model):
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        if not _is_positive_int(n_heads):
            raise ValueError(f"n_heads must be a positive int, got {n_heads!r}")

        kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if not _is_positive_int(kv_heads):
            raise ValueError(f"n_kv_heads must be a positive int, got {kv_heads!r}")
        if n_heads % kv_heads != 0:
            raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={kv_heads}")

        if head_dim is None:
            if d_model % n_heads != 0:
                raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
            resolved_head_dim = d_model // n_heads
        else:
            if not _is_positive_int(head_dim):
                raise ValueError(f"head_dim must be a positive int, got {head_dim!r}")
            resolved_head_dim = head_dim

        if resolved_head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for rotate_half RoPE, got {resolved_head_dim}")
        if not _is_positive_finite(rope_theta):
            raise ValueError(f"rope_theta must be a finite positive number, got {rope_theta!r}")
        if not _is_positive_finite(rms_norm_eps):
            raise ValueError(
                f"rms_norm_eps must be a finite positive number, got {rms_norm_eps!r}"
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = kv_heads
        self.head_dim = resolved_head_dim
        self.n_rep = n_heads // kv_heads
        self.qkv_bias = bool(qkv_bias)
        self.o_bias = bool(o_bias)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)

        self.norm = RMSNorm(d_model, eps=self.rms_norm_eps)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=self.qkv_bias)
        self.k_proj = nn.Linear(d_model, kv_heads * self.head_dim, bias=self.qkv_bias)
        self.v_proj = nn.Linear(d_model, kv_heads * self.head_dim, bias=self.qkv_bias)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=self.o_bias)

    def _rope_cos_sin(
        self,
        seq_len: int,
        past_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device)
                / self.head_dim
            )
        )
        positions = torch.arange(past_len, past_len + seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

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

        past_len = 0
        if state is not None:
            past_k, past_v = state
            past_len = past_k.size(2)

        if q_len == 0:
            next_state: KVCache | None
            if state is not None:
                next_state = state
            elif ctx.mode == "decode":
                empty_kv = h.new_empty(bsz, self.n_kv_heads, 0, self.head_dim)
                next_state = (empty_kv, empty_kv.clone())
            else:
                next_state = None
            empty_out = h.new_empty(bsz, 0, self.n_heads * self.head_dim)
            return x + self.o_proj(empty_out), next_state

        q = self.q_proj(h).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self._rope_cos_sin(q_len, past_len, device=q.device, dtype=q.dtype)
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        if state is not None:
            past_k, past_v = state
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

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
