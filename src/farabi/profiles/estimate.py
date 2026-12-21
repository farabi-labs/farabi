"""Transparent, formula-based total-VRAM estimator for graph specs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

from farabi.profiles.schema import HardwareProfile, normalize_placement

MIB = 1024 * 1024
_ESTIMATED_BYTES_KEYS = frozenset({"weights", "state", "transient"})

BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "nf4": 0.5625,
}


@dataclass(frozen=True)
class MemoryEstimate:
    """Estimated process VRAM footprint for a graph on a HardwareProfile."""

    weights_mib: float
    state_mib: float
    transient_mib: float
    idle_context_mib: float
    total_estimated_mib: float
    fits: bool
    breakdown: dict[str, float]


def _non_negative_number(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{label}: expected finite non-negative number, got {value!r}")
    return float(value)


def _node_bytes_per_param(node_id: str, node_cfg: Mapping[str, Any]) -> float:
    precision = node_cfg.get("precision")
    if not isinstance(precision, str) or not precision.strip():
        raise ValueError(
            f"node {node_id!r}: missing 'precision' required for param_count estimation (no hidden default)"
        )
    prec = precision.strip()
    if prec not in BYTES_PER_PARAM:
        raise ValueError(
            f"node {node_id!r}: unknown precision {prec!r}; expected one of {sorted(BYTES_PER_PARAM)}"
        )
    return BYTES_PER_PARAM[prec]


def _estimate_node_bytes(
    node_id: str,
    node_cfg: Mapping[str, Any],
    *,
    tokens: int,
) -> tuple[float, float, float]:
    override = node_cfg.get("estimated_bytes")
    override_dict: Mapping[str, Any] | None = None
    override_weights_scalar: float | None = None

    if override is not None:
        if isinstance(override, Mapping):
            unknown = sorted(set(override) - _ESTIMATED_BYTES_KEYS)
            if unknown:
                raise ValueError(
                    f"node {node_id!r}.estimated_bytes has unknown keys {unknown}; "
                    f"expected subset of {sorted(_ESTIMATED_BYTES_KEYS)}"
                )
            override_dict = override
        else:
            override_weights_scalar = _non_negative_number(
                override, f"node {node_id!r}.estimated_bytes"
            )

    if override_dict is not None and "weights" in override_dict:
        weights_bytes = _non_negative_number(
            override_dict["weights"], f"node {node_id!r}.estimated_bytes.weights"
        )
    elif override_weights_scalar is not None:
        weights_bytes = override_weights_scalar
    elif "param_count" in node_cfg:
        param_count = _non_negative_number(node_cfg["param_count"], f"node {node_id!r}.param_count")
        weights_bytes = param_count * _node_bytes_per_param(node_id, node_cfg)
    else:
        weights_bytes = 0.0

    if override_dict is not None and "state" in override_dict:
        state_bytes = _non_negative_number(
            override_dict["state"], f"node {node_id!r}.estimated_bytes.state"
        )
    elif "state_bytes_per_token" in node_cfg:
        per_tok = _non_negative_number(
            node_cfg["state_bytes_per_token"], f"node {node_id!r}.state_bytes_per_token"
        )
        state_bytes = per_tok * tokens
    else:
        state_bytes = 0.0

    if override_dict is not None and "transient" in override_dict:
        transient_bytes = _non_negative_number(
            override_dict["transient"], f"node {node_id!r}.estimated_bytes.transient"
        )
    elif "transient_bytes_per_token" in node_cfg:
        per_tok = _non_negative_number(
            node_cfg["transient_bytes_per_token"], f"node {node_id!r}.transient_bytes_per_token"
        )
        transient_bytes = per_tok * tokens
    else:
        transient_bytes = 0.0

    return weights_bytes, state_bytes, transient_bytes


def estimate_graph_memory(
    spec: dict[str, Any],
    profile: HardwareProfile,
    batch_size: int = 1,
    seq_len: int | None = None,
) -> MemoryEstimate:
    """Estimate total process VRAM for ``spec`` on ``profile``.

    ``total_estimated_mib`` includes ``profile.idle_context_mib`` so budgets are
    enforced on total process VRAM (not PyTorch reserved peak alone).
    """
    if not isinstance(spec, Mapping):
        raise ValueError(f"spec must be a mapping, got {type(spec).__name__}")
    nodes = spec.get("nodes", {})
    if not isinstance(nodes, Mapping):
        raise ValueError(f"spec['nodes'] must be a mapping, got {type(nodes).__name__}")

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")

    effective_seq_len = profile.target_context if seq_len is None else seq_len
    if (
        isinstance(effective_seq_len, bool)
        or not isinstance(effective_seq_len, int)
        or effective_seq_len < 1
    ):
        raise ValueError(f"seq_len must be an int >= 1, got {effective_seq_len!r}")

    tokens = batch_size * effective_seq_len
    weights_total = 0.0
    state_total = 0.0
    transient_total = 0.0
    breakdown: dict[str, float] = {}

    for node_id, node_cfg in nodes.items():
        if not isinstance(node_cfg, Mapping):
            raise ValueError(
                f"node {node_id!r}: expected mapping config, got {type(node_cfg).__name__}"
            )
        raw_placement = node_cfg.get("placement")
        if isinstance(raw_placement, str) and raw_placement.strip():
            place_kind = normalize_placement(raw_placement)
            if place_kind in ("cpu", "disk-paged"):
                continue

        w_bytes, s_bytes, t_bytes = _estimate_node_bytes(node_id, node_cfg, tokens=tokens)
        weights_total += w_bytes
        state_total += s_bytes
        transient_total += t_bytes
        breakdown[node_id] = (w_bytes + s_bytes + t_bytes) / MIB

    weights_mib = weights_total / MIB
    state_mib = state_total / MIB
    transient_mib = transient_total / MIB
    idle_context_mib = float(profile.idle_context_mib)
    total_estimated_mib = weights_mib + state_mib + transient_mib + idle_context_mib
    fits = total_estimated_mib <= profile.vram_budget_mib

    return MemoryEstimate(
        weights_mib=weights_mib,
        state_mib=state_mib,
        transient_mib=transient_mib,
        idle_context_mib=idle_context_mib,
        total_estimated_mib=total_estimated_mib,
        fits=fits,
        breakdown=breakdown,
    )
