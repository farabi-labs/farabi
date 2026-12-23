"""Plain token embedding encoder for RoPE-based donor models (no positional addition)."""

from __future__ import annotations

from torch import Tensor, nn

from farabi.core.contracts import ExecContext
from farabi.core.state import CoreState
from farabi.plugins.norms import _is_positive_int


class TokenEmbedEncoder(nn.Module):
    """Embed token IDs without scaling or positional addition.

    Advances the carried integer step offset so ``ModularModel`` keeps
    ``CoreState.step`` accurate during incremental decoding.
    """

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        if not _is_positive_int(vocab_size):
            raise ValueError(f"vocab_size must be a positive int, got {vocab_size!r}")
        if not _is_positive_int(d_model):
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)

    def forward(
        self,
        tokens: Tensor,
        state: int | CoreState | None,
        ctx: ExecContext,
    ) -> tuple[Tensor, int]:
        del ctx  # Unused for plain token lookup.
        if tokens.ndim != 2:
            raise ValueError(f"Expected 2D tokens tensor (B, T), got shape {tuple(tokens.shape)}")

        if state is None:
            step = 0
        elif isinstance(state, CoreState):
            step = state.step
        elif isinstance(state, int) and not isinstance(state, bool):
            step = state
        else:
            raise ValueError(
                f"Expected state to be None, CoreState, or int, got {type(state).__name__}"
            )
        if step < 0:
            raise ValueError(f"Position step must be non-negative, got {step}")

        return self.embed(tokens), step + tokens.size(1)
