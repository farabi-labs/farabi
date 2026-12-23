"""Dual-mode pre-norm gated depthwise causal Conv1d sequence mixer (O(W) state)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from farabi.core.contracts import ExecContext


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class CausalConv1dMixer(nn.Module):
    """Pre-norm gated depthwise causal 1D convolution with an O(W) ring buffer.

    Computes ``x + out_proj(conv(value) * silu(gate))`` after ``LayerNorm(x)``
    and ``value, gate = in_proj(h).chunk(2, dim=-1)``.

    - ``state=None`` in ``train``/``eval`` mode runs full parallel convolution and
      returns ``next_state=None``.
    - ``state=None`` in ``decode`` mode left-pads with zeros and returns the last
      ``kernel_size - 1`` inputs as state (or ``None`` when ``kernel_size == 1``).
    - ``state`` of shape ``(B, inner_dim, kernel_size - 1)`` prepends the buffered
      tokens for exact incremental and chunked parity.
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 4,
        expansion: int = 2,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if not _is_positive_int(d_model):
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        if not _is_positive_int(kernel_size):
            raise ValueError(f"kernel_size must be a positive int, got {kernel_size!r}")
        if not _is_positive_int(expansion):
            raise ValueError(f"expansion must be a positive int, got {expansion!r}")

        self.d_model = d_model
        self.kernel_size = kernel_size
        self.expansion = expansion
        self.inner_dim = d_model * expansion
        self.backend = "torch-fallback"

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.inner_dim, bias=bias)
        self.conv = nn.Conv1d(
            in_channels=self.inner_dim,
            out_channels=self.inner_dim,
            kernel_size=kernel_size,
            groups=self.inner_dim,
            bias=bias,
        )
        self.out_proj = nn.Linear(self.inner_dim, d_model, bias=bias)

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
            raise ValueError("CausalConv1dMixer only supports causal=True")

        bsz = x.size(0)
        pad_len = self.kernel_size - 1
        if x.size(1) == 0:
            if pad_len == 0:
                if state is not None:
                    raise ValueError(
                        f"Expected state=None when kernel_size=1, got shape {tuple(state.shape)}"
                    )
                return x, None
            if state is not None:
                expected = (bsz, self.inner_dim, pad_len)
                if tuple(state.shape) != expected:
                    raise ValueError(
                        f"Expected conv state shape {expected}, got {tuple(state.shape)}"
                    )
                return x, state.clone(memory_format=torch.contiguous_format)
            if ctx.mode == "decode":
                return x, torch.zeros(
                    (bsz, self.inner_dim, pad_len), dtype=x.dtype, device=x.device
                )
            return x, None

        h = self.norm(x)
        value, gate = self.in_proj(h).chunk(2, dim=-1)
        value_t = value.transpose(1, 2)

        next_state: Tensor | None
        if pad_len == 0:
            if state is not None:
                raise ValueError(
                    f"Expected state=None when kernel_size=1, got shape {tuple(state.shape)}"
                )
            conv_in = value_t
            next_state = None
        else:
            if state is not None:
                expected = (bsz, self.inner_dim, pad_len)
                if tuple(state.shape) != expected:
                    raise ValueError(
                        f"Expected conv state shape {expected}, got {tuple(state.shape)}"
                    )
                conv_in = torch.cat([state, value_t], dim=2)
            else:
                conv_in = F.pad(value_t, (pad_len, 0))

            if state is not None or ctx.mode == "decode":
                next_state = conv_in[:, :, -pad_len:].contiguous()
            else:
                next_state = None

        conv_out = self.conv(conv_in).transpose(1, 2)
        y = conv_out * F.silu(gate)
        return x + self.out_proj(y), next_state
