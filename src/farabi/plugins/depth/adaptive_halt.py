"""Adaptive halting depth schedule with ACT-style soft accumulation and decode early exit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import torch
from torch import Tensor, nn

from farabi.core.contracts import ExecContext
from farabi.core.state import CoreState


class AdaptiveHaltSchedule(nn.Module):
    """Loop ``steps`` up to ``max_loops`` under a learned ``halt_gate``.

    - **Training / stateless eval (``state=None`` and ``ctx.mode != "decode"``):**
      uses differentiable stick-breaking ACT accumulation across all
      ``max_loops`` iterations: at loop ``l < max_loops - 1``,
      ``weight_l = p_l * remaining`` and ``remaining = remaining * (1 - p_l)``;
      at loop ``max_loops - 1``, ``weight = remaining`` so weights sum strictly
      to ``1.0``. Saves the weighted ponder cost
      ``ponder_weight * mean_expected_loops`` (fp32 scalar, where
      ``mean_expected_loops`` lies in ``[1.0, max_loops]``) to
      ``self.last_aux_loss``, and sets ``self.last_mean_loops`` to that mean.
    - **Decode (``state is not None`` or ``ctx.mode == "decode"``):**
      runs with collision-free ``per_loop`` state keys
      ``f"loop{loop_idx}:step{step_idx}:{node_id}"`` and freezes each token's
      output, ``loops_used``, and recorded halt probability once
      ``halt_prob >= halt_threshold``. All ``max_loops`` iterations still
      execute on stateful decode so every loop's KV/recurrent cache receives
      every token position identically across chunk boundaries (chunk-invariant
      prefill vs. incremental decode with zero cache gaps). Records
      ``self.last_mean_loops`` and
      ``self.last_aux_loss = ponder_weight * mean_loops`` (fp32).

    Any ``node.last_aux_loss`` emitted across loop iterations is summed per
    ``node_id`` and restored onto ``nodes[node_id].last_aux_loss`` so
    ``ModularModel.forward`` collects the full sum across loops.
    """

    def __init__(
        self,
        steps: Sequence[str],
        d_model: int,
        max_loops: int = 4,
        halt_threshold: float = 0.5,
        ponder_weight: float = 0.01,
    ) -> None:
        super().__init__()
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
            raise ValueError(f"d_model must be a positive int, got {d_model!r}")
        if isinstance(max_loops, bool) or not isinstance(max_loops, int) or max_loops < 1:
            raise ValueError(f"max_loops must be a positive int, got {max_loops!r}")
        if (
            isinstance(halt_threshold, bool)
            or not isinstance(halt_threshold, (int, float))
            or not math.isfinite(halt_threshold)
            or not (0.0 < float(halt_threshold) <= 1.0)
        ):
            raise ValueError(
                f"halt_threshold must be a finite float in (0.0, 1.0], got {halt_threshold!r}"
            )
        if (
            isinstance(ponder_weight, bool)
            or not isinstance(ponder_weight, (int, float))
            or not math.isfinite(ponder_weight)
            or float(ponder_weight) < 0.0
        ):
            raise ValueError(
                f"ponder_weight must be a finite non-negative float, got {ponder_weight!r}"
            )

        self.steps: list[str] = list(steps)
        self.d_model: int = d_model
        self.max_loops: int = max_loops
        self.halt_threshold: float = float(halt_threshold)
        self.ponder_weight: float = float(ponder_weight)

        self.halt_gate = nn.Linear(d_model, 1)
        self.last_aux_loss: Tensor | None = None
        self.last_mean_loops: float = 0.0

    def _run_steps_once(
        self,
        nodes: Mapping[str, nn.Module],
        h: Tensor,
        state: CoreState | None,
        ctx: ExecContext,
        loop_idx: int,
        accumulated_aux: dict[str, Tensor],
    ) -> Tensor:
        for step_idx, node_id in enumerate(self.steps):
            node = nodes[node_id]
            state_key = f"loop{loop_idx}:step{step_idx}:{node_id}"
            node_state = None if state is None else state.node_state(state_key)
            if hasattr(node, "last_aux_loss"):
                node.last_aux_loss = None
            h, next_node_state = node(h, node_state, ctx)
            node_aux = getattr(node, "last_aux_loss", None)
            if isinstance(node_aux, Tensor):
                if node_id in accumulated_aux:
                    accumulated_aux[node_id] = accumulated_aux[node_id] + node_aux
                else:
                    accumulated_aux[node_id] = node_aux
                node.last_aux_loss = None
            if state is not None:
                state.set_node_state(state_key, next_node_state)
        return h

    def forward_nodes(
        self,
        nodes: Mapping[str, nn.Module],
        x: Tensor,
        state: CoreState | None,
        ctx: ExecContext,
    ) -> tuple[Tensor, CoreState | None]:
        """Execute ``self.steps`` adaptively up to ``self.max_loops`` iterations."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, T, D), got shape {tuple(x.shape)}")

        bsz, seq_len, _ = x.shape
        if bsz == 0 or seq_len == 0:
            zero = x.sum().float() * 0.0
            self.last_aux_loss = zero
            self.last_mean_loops = 0.0
            return x, state

        accumulated_aux: dict[str, Tensor] = {}

        if state is None and ctx.mode != "decode":
            remaining = torch.ones(bsz, seq_len, 1, dtype=x.dtype, device=x.device)
            out_acc = torch.zeros_like(x)
            expected_loops = torch.zeros(bsz, seq_len, 1, dtype=torch.float32, device=x.device)
            h = x

            for loop_idx in range(self.max_loops):
                h = self._run_steps_once(nodes, h, None, ctx, loop_idx, accumulated_aux)
                if loop_idx == self.max_loops - 1:
                    weight = remaining
                else:
                    p = torch.sigmoid(self.halt_gate(h))
                    weight = p * remaining
                    remaining = remaining * (1.0 - p)
                out_acc = out_acc + weight * h
                expected_loops = expected_loops + float(loop_idx + 1) * weight.float()

            mean_loops_tensor = expected_loops.mean()
            self.last_aux_loss = self.ponder_weight * mean_loops_tensor
            self.last_mean_loops = float(mean_loops_tensor.detach().item())
            for node_id, total_aux in accumulated_aux.items():
                nodes[node_id].last_aux_loss = total_aux
            return out_acc, None

        # Decode / stateful path: freeze each token at its first halt iteration
        # while continuing through max_loops so deeper-loop KV/recurrent caches
        # stay complete and identical across chunk boundaries.
        active_state = state if state is not None else CoreState()
        halted = torch.zeros(bsz, seq_len, 1, dtype=torch.bool, device=x.device)
        loops_used = torch.zeros(bsz, seq_len, 1, dtype=torch.float32, device=x.device)
        halt_p = torch.zeros(bsz, seq_len, 1, dtype=x.dtype, device=x.device)
        out = x.clone()
        h = x

        for loop_idx in range(self.max_loops):
            h = self._run_steps_once(nodes, h, active_state, ctx, loop_idx, accumulated_aux)
            p = torch.sigmoid(self.halt_gate(h))

            active_mask = ~halted
            out = torch.where(active_mask, h, out)
            halt_p = torch.where(active_mask, p, halt_p)
            loops_used = torch.where(
                active_mask,
                torch.full_like(loops_used, float(loop_idx + 1)),
                loops_used,
            )
            halted = halted | (p >= self.halt_threshold)

        active_state.halt_probs["depth_schedule"] = halt_p.detach()

        mean_loops_tensor = loops_used.mean()
        self.last_aux_loss = self.ponder_weight * mean_loops_tensor
        self.last_mean_loops = float(mean_loops_tensor.detach().item())
        for node_id, total_aux in accumulated_aux.items():
            nodes[node_id].last_aux_loss = total_aux
        return out, active_state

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
                "AdaptiveHaltSchedule.forward requires a 'nodes' mapping; "
                "call forward_nodes(nodes, x, state, ctx) directly."
            )
        return self.forward_nodes(nodes, x, state, ctx)
