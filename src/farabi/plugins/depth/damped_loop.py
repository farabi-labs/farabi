"""Looped depth schedule with damped residual updates and collision-free cache policies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any, Literal

from torch import Tensor, nn

from farabi.core.contracts import ExecContext
from farabi.core.state import CoreState

CachePolicy = Literal["first", "last", "per_loop"]
_ALLOWED_CACHE_POLICIES: frozenset[str] = frozenset({"first", "last", "per_loop"})


def _clone_state_tree(value: Any) -> Any:
    """Recursively clone tensors in a carried state structure to guard against in-place mutation."""
    if isinstance(value, Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {k: _clone_state_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_state_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_state_tree(v) for v in value)
    return value


class DampedLoopSchedule(nn.Module):
    """Execute ``steps`` for ``loops`` iterations with damped updates on loops ``>= 1``.

    On loop ``0``, ``x`` passes directly through ``steps``. On each subsequent
    loop ``l >= 1``, the output is blended with the loop input via::

        x = x_in + damping * (x_out - x_in)

    Cache policies when ``state`` is not ``None`` (``mode="decode"``):
    - ``"per_loop"``: unique state key ``f"loop{loop_idx}:step{step_idx}:{node_id}"``
      per loop+step occurrence, giving exact full-vs-incremental parity.
    - ``"first"``: loop ``0`` reads and persists state under ``node_id`` (or
      ``f"step{step_idx}:{node_id}"`` if ``node_id`` repeats within ``steps``);
      loops ``>= 1`` run against a cloned pre-step snapshot without overwriting
      the persisted slot so cache length stays exact ``seq_len``.
    - ``"last"``: loops ``< loops - 1`` run against a cloned pre-step snapshot
      without overwriting the persisted slot; only loop ``loops - 1`` commits
      its updated state.

    Any ``node.last_aux_loss`` emitted across loop iterations is summed per
    ``node_id`` and restored onto ``nodes[node_id].last_aux_loss`` so
    ``ModularModel.forward`` collects the full sum rather than only the last loop.
    """

    def __init__(
        self,
        steps: Sequence[str],
        loops: int = 2,
        damping: float = 0.5,
        cache_policy: CachePolicy = "per_loop",
    ) -> None:
        super().__init__()
        if isinstance(loops, bool) or not isinstance(loops, int) or loops < 1:
            raise ValueError(f"loops must be a positive int, got {loops!r}")
        if (
            isinstance(damping, bool)
            or not isinstance(damping, (int, float))
            or not math.isfinite(damping)
            or not (0.0 <= float(damping) <= 1.0)
        ):
            raise ValueError(f"damping must be a finite float in [0.0, 1.0], got {damping!r}")
        if cache_policy not in _ALLOWED_CACHE_POLICIES:
            raise ValueError(
                f"Unsupported cache_policy {cache_policy!r}; expected one of "
                f"{sorted(_ALLOWED_CACHE_POLICIES)}"
            )

        self.steps: list[str] = list(steps)
        self.loops: int = loops
        self.damping: float = float(damping)
        self.cache_policy: CachePolicy = cache_policy

        counts: dict[str, int] = {}
        for node_id in self.steps:
            counts[node_id] = counts.get(node_id, 0) + 1
        self._base_state_keys: list[str] = [
            f"step{step_idx}:{node_id}" if counts[node_id] > 1 else node_id
            for step_idx, node_id in enumerate(self.steps)
        ]

    def forward_nodes(
        self,
        nodes: Mapping[str, nn.Module],
        x: Tensor,
        state: CoreState | None,
        ctx: ExecContext,
    ) -> tuple[Tensor, CoreState | None]:
        """Run ``self.steps`` ``self.loops`` times with damping and policy-managed state."""
        prior_states: dict[str, Any] | None = None
        if state is not None and self.cache_policy in ("first", "last"):
            # Snapshot pre-step state so non-committing loops never append onto
            # the current step's KV/recurrent buffer or mutate persisted tensors.
            prior_states = {
                base_key: _clone_state_tree(state.node_state(base_key))
                for base_key in self._base_state_keys
            }

        accumulated_aux: dict[str, Tensor] = {}

        for loop_idx in range(self.loops):
            x_in = x
            for step_idx, (node_id, base_key) in enumerate(
                zip(self.steps, self._base_state_keys)
            ):
                node = nodes[node_id]
                if state is None:
                    node_state = None
                    commit = False
                    state_key = ""
                elif self.cache_policy == "per_loop":
                    state_key = f"loop{loop_idx}:step{step_idx}:{node_id}"
                    node_state = state.node_state(state_key)
                    commit = True
                elif self.cache_policy == "first":
                    state_key = base_key
                    assert prior_states is not None
                    commit = loop_idx == 0
                    node_state = (
                        state.node_state(state_key)
                        if commit
                        else _clone_state_tree(prior_states[base_key])
                    )
                else:  # "last"
                    state_key = base_key
                    assert prior_states is not None
                    commit = loop_idx == self.loops - 1
                    node_state = (
                        state.node_state(state_key)
                        if commit
                        else _clone_state_tree(prior_states[base_key])
                    )

                if hasattr(node, "last_aux_loss"):
                    node.last_aux_loss = None
                x, next_node_state = node(x, node_state, ctx)
                node_aux = getattr(node, "last_aux_loss", None)
                if isinstance(node_aux, Tensor):
                    if node_id in accumulated_aux:
                        accumulated_aux[node_id] = accumulated_aux[node_id] + node_aux
                    else:
                        accumulated_aux[node_id] = node_aux
                    node.last_aux_loss = None

                if state is not None and commit:
                    state.set_node_state(state_key, next_node_state)

            if loop_idx >= 1:
                x = x_in + self.damping * (x - x_in)

        for node_id, total_aux in accumulated_aux.items():
            nodes[node_id].last_aux_loss = total_aux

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
                "DampedLoopSchedule.forward requires a 'nodes' mapping; "
                "call forward_nodes(nodes, x, state, ctx) directly."
            )
        return self.forward_nodes(nodes, x, state, ctx)
