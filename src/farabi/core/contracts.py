"""Dual-mode plugin contracts and metadata schemas for farabi.core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from torch import Tensor

from farabi.core.state import CoreState

PrecisionSpec = Literal["fp32", "bf16", "fp8", "int8", "nf4"]
PlacementSpec = str
StateScaling = Literal["none", "O(1)", "O(W)", "O(T)"]


@dataclass
class ExecContext:
    """Execution context shared across dual-mode core plugin calls."""

    mode: Literal["train", "eval", "decode"]
    seq_len: int
    causal: bool = True
    logits_to_keep: int | None = None


@dataclass(frozen=True)
class PluginMeta:
    """Static, JSON-serializable metadata describing a registered core plugin."""

    name: str
    kind: str
    version: str
    state_scaling: StateScaling
    supported_precisions: tuple[PrecisionSpec, ...]
    kernel_reqs: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary representation of this plugin metadata."""
        return {
            "name": self.name,
            "kind": self.kind,
            "version": self.version,
            "state_scaling": self.state_scaling,
            "supported_precisions": list(self.supported_precisions),
            "kernel_reqs": list(self.kernel_reqs),
            "capabilities": list(self.capabilities),
        }


@runtime_checkable
class Encoder(Protocol):
    """Maps input token/byte IDs into hidden states and updated state."""

    def forward(
        self,
        tokens: Tensor,
        state: CoreState | Any,
        ctx: ExecContext,
    ) -> tuple[Tensor, Any]: ...


@runtime_checkable
class SequenceMixer(Protocol):
    """Dual-mode sequence mixing primitive (attention, recurrence, conv, etc.)."""

    def forward(
        self,
        x: Tensor,
        state: Any,
        ctx: ExecContext,
    ) -> tuple[Tensor, Any]: ...


@runtime_checkable
class ChannelMixer(Protocol):
    """Dual-mode channel mixing primitive (dense MLP, SwiGLU, sparse, MoE)."""

    def forward(
        self,
        x: Tensor,
        state: Any,
        ctx: ExecContext,
    ) -> tuple[Tensor, Any]: ...


@runtime_checkable
class DepthSchedule(Protocol):
    """Executes a declarative sequence/loop/DAG of named nodes."""

    def forward(
        self,
        x: Tensor,
        state: CoreState | None,
        ctx: ExecContext,
    ) -> tuple[Tensor, Any]: ...


@runtime_checkable
class MemoryModule(Protocol):
    """Optional external/working memory primitive."""

    def forward(
        self,
        x: Tensor,
        state: Any,
        ctx: ExecContext,
    ) -> tuple[Tensor, Any]: ...


@runtime_checkable
class Readout(Protocol):
    """Maps hidden states into typed output tensors (logits, halt, action masks)."""

    def forward(
        self,
        x: Tensor,
        state: Any,
        ctx: ExecContext,
    ) -> tuple[dict[str, Tensor], Any]: ...
