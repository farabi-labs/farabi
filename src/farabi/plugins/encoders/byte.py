"""Byte-level token encoder with sinusoidal positional encoding."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from farabi.core.contracts import ExecContext
from farabi.core.state import CoreState


class ByteEncoder(nn.Module):
    """Embed token/byte IDs and add sinusoidal positional encodings.

    Supports stateless full-sequence encoding (``state=None``) and incremental
    decoding with a carried integer step offset (or ``CoreState.step``).
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 256,
        max_seq_len: int = 8192,
        init_std: float | None = None,
        embed_scale: float | None = None,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")

        if init_std is None:
            resolved_init_std = d_model**-0.5
        elif isinstance(init_std, bool) or not isinstance(init_std, (int, float)):
            raise ValueError(f"init_std must be a finite positive number, got {init_std!r}")
        else:
            resolved_init_std = float(init_std)

        if embed_scale is None:
            resolved_embed_scale = math.sqrt(d_model)
        elif isinstance(embed_scale, bool) or not isinstance(embed_scale, (int, float)):
            raise ValueError(f"embed_scale must be a finite positive number, got {embed_scale!r}")
        else:
            resolved_embed_scale = float(embed_scale)

        if not math.isfinite(resolved_init_std) or resolved_init_std <= 0:
            raise ValueError(f"init_std must be finite and positive, got {init_std!r}")
        if not math.isfinite(resolved_embed_scale) or resolved_embed_scale <= 0:
            raise ValueError(f"embed_scale must be finite and positive, got {embed_scale!r}")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.init_std = resolved_init_std
        self.embed_scale = resolved_embed_scale

        self.embed = nn.Embedding(vocab_size, d_model)
        # Match MicroLM: std d^-0.5 keeps tied-readout initial logits near unit scale;
        # embed_scale = sqrt(d) keeps token embeddings on the same scale as positions.
        nn.init.normal_(self.embed.weight, std=self.init_std)

        position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_seq_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe, persistent=False)

    def forward(
        self,
        tokens: Tensor,
        state: int | CoreState | None,
        ctx: ExecContext,
    ) -> tuple[Tensor, int]:
        del ctx  # Unused for stateless sinusoidal offset encoding.
        if tokens.ndim != 2:
            raise ValueError(f"Expected 2D tokens tensor (B, T), got shape {tuple(tokens.shape)}")

        if state is None:
            step = 0
        elif isinstance(state, CoreState):
            step = state.step
        else:
            step = int(state)

        seq_len = tokens.size(1)
        end = step + seq_len
        if step < 0 or end > self.max_seq_len:
            raise ValueError(
                f"Position range [{step}, {end}) exceeds max_seq_len={self.max_seq_len}"
            )

        hidden = self.embed(tokens) * self.embed_scale
        pos = self.pe[step:end].to(device=hidden.device, dtype=hidden.dtype).unsqueeze(0)
        return hidden + pos, end
