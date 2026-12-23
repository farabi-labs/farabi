"""Dual-mode pre-norm gated delta-rule linear attention mixer (O(1) fp32 state)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class GatedDeltaNetMixer(nn.Module):
    """Pre-norm gated delta-rule linear attention with O(1) fp32 recurrent state.

    Maintains a fixed-size state matrix ``S`` of shape ``(B, n_heads, head_dim, head_dim)``
    strictly in ``torch.float32`` regardless of input/weight precision for numerical
    stability. For each timestep ``t`` with L2-normalized ``q_t`` and ``k_t``:

    - ``S = sigmoid(g_t) * S``
    - ``v_pred = (k_t.unsqueeze(-2) @ S).squeeze(-2)``
    - ``S = S + sigmoid(b_t) * einsum("bhk,bhv->bhkv", k_t, v_t - v_pred)``
    - ``y_t = (q_t.unsqueeze(-2) @ S).squeeze(-2)``

    This reference implementation executes sequentially in pure PyTorch
    (``backend="torch-fallback"``) and returns ``next_state=None`` when
    ``state=None`` in ``train``/``eval`` mode.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        head_dim: int | None = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if not _is_positive_int(d_model):
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        if not _is_positive_int(n_heads):
            raise ValueError(f"n_heads must be a positive int, got {n_heads!r}")

        if head_dim is None:
            if d_model % n_heads != 0:
                raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
            resolved_head_dim = d_model // n_heads
        else:
            if not _is_positive_int(head_dim):
                raise ValueError(f"head_dim must be a positive int, got {head_dim!r}")
            resolved_head_dim = head_dim

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = resolved_head_dim
        self.inner_dim = n_heads * resolved_head_dim
        self.backend = "torch-fallback"

        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=bias)
        self.g_proj = nn.Linear(d_model, n_heads, bias=bias)
        self.b_proj = nn.Linear(d_model, n_heads, bias=bias)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=bias)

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
            raise ValueError("GatedDeltaNetMixer only supports causal=True")

        bsz, seq_len, _ = x.shape
        expected_state_shape = (bsz, self.n_heads, self.head_dim, self.head_dim)
        if state is not None:
            if tuple(state.shape) != expected_state_shape:
                raise ValueError(
                    f"Expected gated_deltanet state shape {expected_state_shape}, "
                    f"got {tuple(state.shape)}"
                )
            s_state = state.to(device=x.device, dtype=torch.float32)
        else:
            s_state = torch.zeros(expected_state_shape, device=x.device, dtype=torch.float32)

        h = self.norm(x)
        q_raw = self.q_proj(h)
        k_raw = self.k_proj(h)
        v_raw = self.v_proj(h)
        g_raw = self.g_proj(h)
        b_raw = self.b_proj(h)

        if seq_len == 0:
            y = x.new_empty(bsz, 0, self.inner_dim)
        else:
            with torch.autocast(device_type=x.device.type, enabled=False):
                q = F.normalize(
                    q_raw.view(bsz, seq_len, self.n_heads, self.head_dim).to(dtype=torch.float32),
                    p=2,
                    dim=-1,
                    eps=1e-6,
                )
                k = F.normalize(
                    k_raw.view(bsz, seq_len, self.n_heads, self.head_dim).to(dtype=torch.float32),
                    p=2,
                    dim=-1,
                    eps=1e-6,
                )
                v = v_raw.view(bsz, seq_len, self.n_heads, self.head_dim).to(dtype=torch.float32)
                alpha = torch.sigmoid(g_raw.to(dtype=torch.float32)).unsqueeze(-1).unsqueeze(-1)
                beta = torch.sigmoid(b_raw.to(dtype=torch.float32)).unsqueeze(-1).unsqueeze(-1)

                outputs: list[Tensor] = []
                for t in range(seq_len):
                    q_t = q[:, t]
                    k_t = k[:, t]
                    v_t = v[:, t]
                    s_state = alpha[:, t] * s_state
                    v_pred = (k_t.unsqueeze(-2) @ s_state).squeeze(-2)
                    s_state = s_state + beta[:, t] * torch.einsum(
                        "bhk,bhv->bhkv", k_t, v_t - v_pred
                    )
                    y_t = (q_t.unsqueeze(-2) @ s_state).squeeze(-2)
                    outputs.append(y_t)
                y = torch.stack(outputs, dim=1).reshape(bsz, seq_len, self.inner_dim)
            y = y.to(dtype=x.dtype)

        next_state: Tensor | None = s_state if (state is not None or ctx.mode == "decode") else None
        return x + self.o_proj(y), next_state
