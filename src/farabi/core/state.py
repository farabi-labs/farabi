"""Generic carried state container for dual-mode modular core execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from torch import Tensor


def _detach_tree(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.detach()
    if isinstance(value, dict):
        return {k: _detach_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_detach_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_detach_tree(v) for v in value)
    return value


def _slice_tree(value: Any, indices: Tensor | slice) -> Any:
    if isinstance(value, Tensor):
        if value.ndim == 0:
            return value
        return value[indices]
    if isinstance(value, dict):
        return {k: _slice_tree(v, indices) for k, v in value.items()}
    if isinstance(value, list):
        return [_slice_tree(v, indices) for v in value]
    if isinstance(value, tuple):
        return tuple(_slice_tree(v, indices) for v in value)
    return value


def _collect_tensor_bytes(
    value: Any,
    seen_ids: set[int],
    ptr_bytes: dict[tuple[str, int], int],
) -> None:
    if isinstance(value, Tensor):
        obj_id = id(value)
        if obj_id in seen_ids:
            return
        seen_ids.add(obj_id)
        nbytes = value.numel() * value.element_size()
        if nbytes == 0:
            return
        ptr = value.data_ptr()
        if ptr != 0:
            key = (str(value.device), ptr)
            if nbytes > ptr_bytes.get(key, 0):
                ptr_bytes[key] = nbytes
        else:
            ptr_bytes[(f"{value.device}#id", obj_id)] = nbytes
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_tensor_bytes(item, seen_ids, ptr_bytes)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _collect_tensor_bytes(item, seen_ids, ptr_bytes)


@dataclass
class CoreState:
    """Arbitrary per-node carried state plus execution metadata.

    Supports KV tuples, fixed-size recurrent matrices, conv buffers, external
    memory slots, and stateless ``None`` entries simultaneously in one graph.
    """

    states: dict[str, Any] = field(default_factory=dict)
    step: int = 0
    positions: Tensor | None = None
    attention_mask: Tensor | None = None
    halt_probs: dict[str, Tensor] = field(default_factory=dict)
    aux_losses: dict[str, Tensor] = field(default_factory=dict)

    def node_state(self, node_id: str) -> Any:
        """Return the carried state for ``node_id``, or ``None`` if absent."""
        return self.states.get(node_id)

    def set_node_state(self, node_id: str, value: Any) -> None:
        """Store carried state ``value`` under ``node_id``."""
        self.states[node_id] = value

    def detach(self) -> CoreState:
        """Return a new CoreState with all tensors detached from autograd."""
        return CoreState(
            states=_detach_tree(self.states),
            step=self.step,
            positions=_detach_tree(self.positions),
            attention_mask=_detach_tree(self.attention_mask),
            halt_probs=_detach_tree(self.halt_probs),
            aux_losses=_detach_tree(self.aux_losses),
        )

    def slice_batch(self, indices: Tensor | slice) -> CoreState:
        """Return a new CoreState sliced along batch dim 0 without mutating self."""
        return CoreState(
            states=_slice_tree(self.states, indices),
            step=self.step,
            positions=_slice_tree(self.positions, indices),
            attention_mask=_slice_tree(self.attention_mask, indices),
            halt_probs=_slice_tree(self.halt_probs, indices),
            aux_losses=_slice_tree(self.aux_losses, indices),
        )

    def memory_bytes(self) -> int:
        """Return exact byte total across unique tensors held in this state."""
        seen_ids: set[int] = set()
        ptr_bytes: dict[tuple[str, int], int] = {}
        _collect_tensor_bytes(self.states, seen_ids, ptr_bytes)
        _collect_tensor_bytes(self.positions, seen_ids, ptr_bytes)
        _collect_tensor_bytes(self.attention_mask, seen_ids, ptr_bytes)
        _collect_tensor_bytes(self.halt_probs, seen_ids, ptr_bytes)
        _collect_tensor_bytes(self.aux_losses, seen_ids, ptr_bytes)
        return sum(ptr_bytes.values())

    def reset(self) -> CoreState:
        """Clear carried states and execution metadata in place and return self."""
        self.states.clear()
        self.step = 0
        self.positions = None
        self.attention_mask = None
        self.halt_probs.clear()
        self.aux_losses.clear()
        return self
