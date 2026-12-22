"""Sequential depth schedule executing named nodes with per-node CoreState."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from torch import Tensor, nn

from farabi.core.contracts import ExecContext
from farabi.core.state import CoreState


class SequentialSchedule(nn.Module):
    """Execute a fixed sequence of named nodes, threading per-node state in ``CoreState``."""

    def __init__(self, steps: Sequence[str]) -> None:
        super().__init__()
        self.steps: list[str] = list(steps)
        counts: dict[str, int] = {}
        for node_id in self.steps:
            counts[node_id] = counts.get(node_id, 0) + 1
        # Keep unique node_ids unchanged; disambiguate repeated steps so KV caches never collide.
        self._state_keys: list[str] = [
            f"{idx}:{node_id}" if counts[node_id] > 1 else node_id
            for idx, node_id in enumerate(self.steps)
        ]

    def forward_nodes(
        self,
        nodes: Mapping[str, nn.Module],
        x: Tensor,
        state: CoreState | None,
        ctx: ExecContext,
    ) -> tuple[Tensor, CoreState | None]:
        """Run ``self.steps`` in order against ``nodes``, updating ``state`` per occurrence."""
        for node_id, state_key in zip(self.steps, self._state_keys):
            node = nodes[node_id]
            node_state = None if state is None else state.node_state(state_key)
            x, next_node_state = node(x, node_state, ctx)
            if state is not None:
                state.set_node_state(state_key, next_node_state)
        return x, state

    def forward(
        self,
        x: Tensor,
        state: CoreState | None,
        ctx: ExecContext,
        *,
        nodes: Mapping[str, nn.Module] | None = None,
    ) -> tuple[Tensor, CoreState | None]:
        if nodes is None:
            raise ValueError(
                "SequentialSchedule.forward requires a 'nodes' mapping; "
                "call forward_nodes(nodes, x, state, ctx) directly."
            )
        return self.forward_nodes(nodes, x, state, ctx)
