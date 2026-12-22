"""Dual-mode explicit external working memory bank (O(1) slot state)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class SlotWorkingMemory(nn.Module):
    """Decoupled fixed-size working memory bank carried inside ``CoreState``.

    Maintains a bank of ``n_slots`` vectors of shape ``(B, n_slots, d_model)``
    with O(1) memory scaling in sequence length. Processes tokens in strict
    causal order for exact ``full`` vs. ``incremental`` parity:

    1. **Read:** token ``x_t`` cross-attends over current ``mem`` and adds a
       gated residual into ``x_t``.
    2. **Write:** incoming token ``x_t`` updates each slot via a learned gate
       ``g_t = sigmoid(W_g([mem_norm(mem), k_t]))``, computing
       ``mem = (1 - g_t) * mem + g_t * v_t``.

    When ``state=None``, the bank is initialized from the learnable
    ``init_slots`` parameter of shape ``(1, n_slots, d_model)``. Returns
    ``next_state=None`` when ``state=None`` outside ``decode`` mode.
    """

    def __init__(
        self,
        d_model: int,
        n_slots: int = 16,
        n_heads: int = 4,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if not _is_positive_int(d_model):
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        if not _is_positive_int(n_slots):
            raise ValueError(f"n_slots must be a positive int, got {n_slots!r}")
        if not _is_positive_int(n_heads):
            raise ValueError(f"n_heads must be a positive int, got {n_heads!r}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        self.d_model = d_model
        self.n_slots = n_slots
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.init_slots = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.02)

        self.read_norm = nn.LayerNorm(d_model)
        self.mem_norm = nn.LayerNorm(d_model)

        self.read_q = nn.Linear(d_model, d_model, bias=bias)
        self.read_k = nn.Linear(d_model, d_model, bias=bias)
        self.read_v = nn.Linear(d_model, d_model, bias=bias)
        self.read_o = nn.Linear(d_model, d_model, bias=bias)
        self.read_gate = nn.Linear(d_model, d_model, bias=bias)

        self.write_k = nn.Linear(d_model, d_model, bias=bias)
        self.write_v = nn.Linear(d_model, d_model, bias=bias)
        self.write_gate = nn.Linear(2 * d_model, d_model, bias=bias)

    def forward(
        self,
        x: Tensor,
        state: Tensor | None,
        ctx: ExecContext,
    ) -> tuple[Tensor, Tensor | None]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, T, D), got shape {tuple(x.shape)}")
        if x.size(2) != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {x.size(2)}")
        if not ctx.causal:
            raise ValueError("SlotWorkingMemory only supports causal=True")

        bsz, seq_len, _ = x.shape
        expected_state_shape = (bsz, self.n_slots, self.d_model)
        if state is not None:
            if tuple(state.shape) != expected_state_shape:
                raise ValueError(
                    f"Expected slot_working_memory state shape {expected_state_shape}, "
                    f"got {tuple(state.shape)}"
                )
            mem = state.to(device=x.device, dtype=x.dtype)
        else:
            mem = self.init_slots.to(device=x.device, dtype=x.dtype).expand(bsz, -1, -1)

        if seq_len == 0:
            y = x.new_empty(bsz, 0, self.d_model)
        else:
            h = self.read_norm(x)
            q_all = self.read_q(h).view(bsz, seq_len, self.n_heads, self.head_dim)
            rg_all = torch.sigmoid(self.read_gate(h))
            wk_all = self.write_k(h)
            wv_all = self.write_v(h)

            outputs: list[Tensor] = []
            for t in range(seq_len):
                # 1. Read: token x_t cross-attends over current memory slots.
                m_norm = self.mem_norm(mem)
                q_t = q_all[:, t : t + 1].transpose(1, 2)
                k_mem = self.read_k(m_norm).view(bsz, self.n_slots, self.n_heads, self.head_dim)
                v_mem = self.read_v(m_norm).view(bsz, self.n_slots, self.n_heads, self.head_dim)
                k_mem = k_mem.transpose(1, 2)
                v_mem = v_mem.transpose(1, 2)

                attn_out = F.scaled_dot_product_attention(q_t, k_mem, v_mem, is_causal=False)
                attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, self.d_model)
                read_out = self.read_o(attn_out)
                y_t = x[:, t : t + 1] + rg_all[:, t : t + 1] * read_out
                outputs.append(y_t)

                # 2. Write: content-gated slot update from incoming token x_t.
                wk_t = wk_all[:, t : t + 1].expand(-1, self.n_slots, -1)
                wv_t = wv_all[:, t : t + 1]
                g_t = torch.sigmoid(self.write_gate(torch.cat([m_norm, wk_t], dim=-1)))
                mem = (1.0 - g_t) * mem + g_t * wv_t

            y = torch.cat(outputs, dim=1)

        next_state: Tensor | None = mem if (state is not None or ctx.mode == "decode") else None
        return y, next_state
