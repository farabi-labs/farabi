"""Declarative GraphSpec YAML schema, validator, and dual-mode ModularModel."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn
import yaml

from farabi.core.contracts import ExecContext, PlacementSpec, PrecisionSpec
from farabi.core.registry import REGISTRY, PluginRegistry
from farabi.core.state import CoreState
from farabi.profiles import (
    HardwareProfile,
    MemoryEstimate,
    estimate_graph_memory,
    normalize_placement,
    validate_precision_placement,
)

OriginKind = Literal["scratch", "transplant", "distilled"]
_ALLOWED_ORIGINS: frozenset[str] = frozenset({"scratch", "transplant", "distilled"})
_PRECISION_TO_DTYPE: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
}
_ESTIMATOR_HINT_KEYS: tuple[str, ...] = (
    "param_count",
    "state_bytes_per_token",
    "transient_bytes_per_token",
    "estimated_bytes",
)


@dataclass
class NodeSpec:
    """Declarative specification for a single plugin node in a graph."""

    plugin: str
    kind: str
    config: dict[str, Any]
    precision: PrecisionSpec
    placement: PlacementSpec

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-safe dictionary representation of this node."""
        return {
            "plugin": self.plugin,
            "kind": self.kind,
            "config": copy.deepcopy(self.config),
            "precision": self.precision,
            "placement": self.placement,
        }


@dataclass
class GraphSpec:
    """Declarative specification for a complete dual-mode modular model graph."""

    schema_version: int
    id: str
    description: str
    license: str
    origin: OriginKind
    target_profile: str
    encoder: NodeSpec
    nodes: dict[str, NodeSpec]
    depth_schedule: dict[str, Any]
    memory: NodeSpec | None
    readouts: dict[str, NodeSpec]
    source_weights: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-safe dictionary representation of this graph."""
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "id": self.id,
            "description": self.description,
            "license": self.license,
            "origin": self.origin,
            "target_profile": self.target_profile,
            "encoder": self.encoder.to_dict(),
            "nodes": {node_id: node.to_dict() for node_id, node in self.nodes.items()},
            "depth_schedule": copy.deepcopy(self.depth_schedule),
            "memory": None if self.memory is None else self.memory.to_dict(),
            "readouts": {
                readout_id: readout.to_dict() for readout_id, readout in self.readouts.items()
            },
        }
        if self.source_weights is not None:
            out["source_weights"] = copy.deepcopy(self.source_weights)
        return out


def _parse_node_spec(raw: Any, label: str) -> NodeSpec:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label}: expected mapping, got {type(raw).__name__}")
    plugin = raw.get("plugin")
    kind = raw.get("kind")
    if not isinstance(plugin, str) or not plugin.strip():
        raise ValueError(f"{label}: 'plugin' must be a non-empty string")
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError(f"{label}: 'kind' must be a non-empty string")

    raw_cfg = raw.get("config")
    if raw_cfg is None:
        config: dict[str, Any] = {}
    elif isinstance(raw_cfg, Mapping):
        config = copy.deepcopy(dict(raw_cfg))
    else:
        raise ValueError(f"{label}: 'config' must be a mapping, got {type(raw_cfg).__name__}")

    # Preserve missing/empty precision and placement so validate_graph() fails loudly
    # before parameter allocation rather than silently applying a default.
    precision = raw.get("precision")
    placement = raw.get("placement")
    return NodeSpec(
        plugin=plugin.strip(),
        kind=kind.strip(),
        config=config,
        precision=precision,  # type: ignore[arg-type]
        placement=placement,  # type: ignore[arg-type]
    )


def load_graph_spec(path: Path) -> GraphSpec:
    """Load a GraphSpec from a YAML file without applying precision/placement defaults."""
    file_path = Path(path)
    data = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"{file_path}: graph spec must be a YAML mapping")

    required_keys = (
        "schema_version",
        "id",
        "description",
        "license",
        "origin",
        "target_profile",
        "encoder",
        "nodes",
        "depth_schedule",
        "readouts",
    )
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(f"{file_path}: missing required GraphSpec keys {missing}")

    schema_version = data["schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise ValueError(f"{file_path}: schema_version must be an int, got {schema_version!r}")

    origin = data["origin"]
    if origin not in _ALLOWED_ORIGINS:
        raise ValueError(
            f"{file_path}: invalid origin {origin!r}; expected one of {sorted(_ALLOWED_ORIGINS)}"
        )

    for str_key in ("id", "description", "license", "target_profile"):
        val = data[str_key]
        if not isinstance(val, str):
            raise ValueError(f"{file_path}: {str_key} must be a string, got {type(val).__name__}")

    raw_nodes = data["nodes"]
    if not isinstance(raw_nodes, Mapping):
        raise ValueError(f"{file_path}: 'nodes' must be a mapping")
    nodes = {
        str(node_id): _parse_node_spec(node_cfg, f"{file_path}:nodes.{node_id}")
        for node_id, node_cfg in raw_nodes.items()
    }

    raw_schedule = data["depth_schedule"]
    if not isinstance(raw_schedule, Mapping):
        raise ValueError(f"{file_path}: 'depth_schedule' must be a mapping")

    raw_memory = data.get("memory")
    memory = None if raw_memory is None else _parse_node_spec(raw_memory, f"{file_path}:memory")

    raw_readouts = data["readouts"]
    if not isinstance(raw_readouts, Mapping):
        raise ValueError(f"{file_path}: 'readouts' must be a mapping")
    readouts = {
        str(readout_id): _parse_node_spec(readout_cfg, f"{file_path}:readouts.{readout_id}")
        for readout_id, readout_cfg in raw_readouts.items()
    }

    raw_source_weights = data.get("source_weights")
    if raw_source_weights is None:
        source_weights: dict[str, Any] | None = None
    elif isinstance(raw_source_weights, Mapping):
        source_weights = copy.deepcopy(dict(raw_source_weights))
    else:
        raise ValueError(
            f"{file_path}: 'source_weights' must be a mapping or null, "
            f"got {type(raw_source_weights).__name__}"
        )

    return GraphSpec(
        schema_version=schema_version,
        id=data["id"],
        description=data["description"],
        license=data["license"],
        origin=origin,
        target_profile=data["target_profile"],
        encoder=_parse_node_spec(data["encoder"], f"{file_path}:encoder"),
        nodes=nodes,
        depth_schedule=copy.deepcopy(dict(raw_schedule)),
        memory=memory,
        readouts=readouts,
        source_weights=source_weights,
    )


def save_graph_spec(spec: GraphSpec, path: Path) -> None:
    """Serialize a GraphSpec to a YAML file, creating parent directories if needed."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        yaml.safe_dump(spec.to_dict(), sort_keys=False),
        encoding="utf-8",
    )


def _iter_labeled_nodes(spec: GraphSpec) -> list[tuple[str, NodeSpec]]:
    labeled: list[tuple[str, NodeSpec]] = [("encoder", spec.encoder)]
    for node_id, node_spec in spec.nodes.items():
        labeled.append((f"nodes.{node_id}", node_spec))
    if spec.memory is not None:
        labeled.append(("memory", spec.memory))
    for readout_id, readout_spec in spec.readouts.items():
        labeled.append((f"readouts.{readout_id}", readout_spec))
    return labeled


def _resolve_tied_source_node(spec: GraphSpec, tied_from: str) -> tuple[str, NodeSpec, list[str]] | None:
    parts = tied_from.split(".")
    if len(parts) < 2 or any(not p for p in parts):
        return None
    root = parts[0]
    if root == "encoder":
        return ("encoder", spec.encoder, parts[1:])
    if root == "memory":
        if spec.memory is None:
            return None
        return ("memory", spec.memory, parts[1:])
    if root == "nodes":
        if len(parts) < 3 or parts[1] not in spec.nodes:
            return None
        return (f"nodes.{parts[1]}", spec.nodes[parts[1]], parts[2:])
    return None


def _validate_graph_static(
    spec: GraphSpec,
    *,
    mode: str,
    allow_cpu_offload: bool,
    registry: PluginRegistry,
) -> tuple[list[str], list[tuple[str, NodeSpec]]]:
    errors: list[str] = []
    labeled_nodes = _iter_labeled_nodes(spec)

    pp_input = {
        label: {"precision": node.precision, "placement": node.placement}
        for label, node in labeled_nodes
    }
    errors.extend(
        validate_precision_placement(pp_input, mode=mode, allow_cpu_offload=allow_cpu_offload)
    )

    for label, node in labeled_nodes:
        try:
            meta, _ = registry.get(node.kind, node.plugin)
        except KeyError as exc:
            errors.append(f"node {label!r}: {exc.args[0]}")
            continue
        if isinstance(node.precision, str) and node.precision.strip():
            prec = node.precision.strip()
            if prec not in meta.supported_precisions:
                errors.append(
                    f"node {label!r}: precision {prec!r} not in plugin "
                    f"({node.kind!r}, {node.plugin!r}) supported_precisions "
                    f"{list(meta.supported_precisions)}"
                )

    schedule = spec.depth_schedule
    if not isinstance(schedule, Mapping):
        errors.append(f"depth_schedule must be a mapping, got {type(schedule).__name__}")
    else:
        sched_plugin = schedule.get("plugin")
        sched_kind = schedule.get("kind", "depth")
        if not isinstance(sched_plugin, str) or not sched_plugin.strip():
            errors.append("depth_schedule.plugin must be a non-empty string")
        elif not isinstance(sched_kind, str) or not sched_kind.strip():
            errors.append("depth_schedule.kind must be a non-empty string")
        else:
            try:
                registry.get(sched_kind.strip(), sched_plugin.strip())
            except KeyError as exc:
                errors.append(f"depth_schedule: {exc.args[0]}")

        sched_config = schedule.get("config")
        if sched_config is not None and not isinstance(sched_config, Mapping):
            errors.append(
                f"depth_schedule.config must be a mapping or null, got {type(sched_config).__name__}"
            )

        steps = schedule.get("steps")
        if isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence):
            errors.append("depth_schedule.steps must be a sequence of node IDs")
        else:
            for idx, step_ref in enumerate(steps):
                if not isinstance(step_ref, str) or step_ref not in spec.nodes:
                    errors.append(
                        f"depth_schedule.steps[{idx}] references unknown node {step_ref!r}"
                    )

    # Phase 1 ruling: reject mixed (precision, placement) across nodes because
    # cross-node boundary dtype/device transfers are not yet implemented.
    valid_tuples: dict[str, tuple[str, str]] = {}
    for label, node in labeled_nodes:
        if (
            isinstance(node.precision, str)
            and node.precision.strip()
            and isinstance(node.placement, str)
            and node.placement.strip()
        ):
            valid_tuples[label] = (node.precision.strip(), node.placement.strip())
    unique_tuples = sorted(set(valid_tuples.values()))
    if len(unique_tuples) > 1:
        detail = ", ".join(f"{label}={pair}" for label, pair in valid_tuples.items())
        errors.append(
            f"mixed (precision, placement) across nodes is not supported in Phase 1 "
            f"(cross-node boundary transfers are not yet implemented): {unique_tuples} ({detail})"
        )

    for readout_id, readout_spec in spec.readouts.items():
        if "tied_from" not in readout_spec.config:
            continue
        tied_from = readout_spec.config["tied_from"]
        if not isinstance(tied_from, str) or not tied_from.strip():
            errors.append(
                f"readouts.{readout_id}.config.tied_from must be a non-empty string, "
                f"got {tied_from!r}"
            )
            continue
        resolved = _resolve_tied_source_node(spec, tied_from.strip())
        if resolved is None:
            errors.append(
                f"readouts.{readout_id}.config.tied_from references unknown path {tied_from!r}"
            )
            continue
        src_label, src_node, _ = resolved
        if readout_spec.precision != src_node.precision:
            errors.append(
                f"readouts.{readout_id}: tied_from {tied_from!r} requires matching precision "
                f"(got {readout_spec.precision!r} vs {src_label} {src_node.precision!r})"
            )
        if readout_spec.placement != src_node.placement:
            errors.append(
                f"readouts.{readout_id}: tied_from {tied_from!r} requires matching placement "
                f"(got {readout_spec.placement!r} vs {src_label} {src_node.placement!r})"
            )

    return errors, labeled_nodes


def _compute_depth_schedule_state_multipliers(spec: GraphSpec) -> dict[str, int]:
    """Return per-node decode state multipliers for looping depth schedules."""
    schedule = spec.depth_schedule
    if not isinstance(schedule, Mapping):
        return {}
    sched_plugin = schedule.get("plugin")
    if not isinstance(sched_plugin, str) or not sched_plugin.strip():
        return {}
    plugin = sched_plugin.strip()
    steps = schedule.get("steps")
    if isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence):
        return {}
    raw_cfg = schedule.get("config")
    sched_cfg = raw_cfg if isinstance(raw_cfg, Mapping) else {}

    loop_factor: int | None = None
    if plugin == "damped_loop":
        if sched_cfg.get("cache_policy", "per_loop") == "per_loop":
            loops = sched_cfg.get("loops", 2)
            if isinstance(loops, int) and not isinstance(loops, bool) and loops > 0:
                loop_factor = loops
        elif sched_cfg.get("cache_policy") in ("first", "last"):
            loop_factor = 1
    elif plugin == "adaptive_halt":
        max_loops = sched_cfg.get("max_loops", 4)
        if isinstance(max_loops, int) and not isinstance(max_loops, bool) and max_loops > 0:
            loop_factor = max_loops
    elif plugin == "sequential":
        loop_factor = 1

    if loop_factor is None:
        return {}

    multipliers: dict[str, int] = {}
    for node_id in spec.nodes:
        count = steps.count(node_id)
        if count > 0:
            multipliers[f"nodes.{node_id}"] = loop_factor * count
    return multipliers


def _add_depth_schedule_estimator_entry(
    spec: GraphSpec,
    estimator_nodes: dict[str, dict[str, Any]],
    hint_errors: list[str],
    registry: PluginRegistry,
    *,
    target_context: int | None,
) -> None:
    """Include depth schedule plugin parameter/state hints placed on the encoder device."""
    schedule = spec.depth_schedule
    if not isinstance(schedule, Mapping):
        return
    sched_plugin = schedule.get("plugin")
    sched_kind = schedule.get("kind", "depth")
    if (
        not isinstance(sched_plugin, str)
        or not sched_plugin.strip()
        or not isinstance(sched_kind, str)
        or not sched_kind.strip()
    ):
        return
    estimator = registry.get_estimator(sched_kind.strip(), sched_plugin.strip())
    if estimator is None:
        return
    raw_cfg = schedule.get("config")
    sched_cfg = raw_cfg if isinstance(raw_cfg, Mapping) else {}
    enc_prec = spec.encoder.precision.strip() if isinstance(spec.encoder.precision, str) else ""
    try:
        hint = estimator(sched_cfg, enc_prec)
    except ValueError as exc:
        hint_errors.append(f"depth_schedule: {exc}")
        return

    if not (
        hint.param_count > 0
        or hint.fixed_state_bytes > 0
        or hint.state_bytes_per_token > 0
    ):
        return

    entry: dict[str, Any] = {
        "precision": spec.encoder.precision,
        "placement": spec.encoder.placement,
        "param_count": hint.param_count,
    }
    if hint.fixed_state_bytes > 0:
        if target_context is None and hint.state_bytes_per_token > 0:
            hint_errors.append(
                "depth_schedule: target_context is required to combine "
                "fixed_state_bytes and state_bytes_per_token"
            )
            return
        entry["estimated_bytes"] = {
            "state": hint.fixed_state_bytes + hint.state_bytes_per_token * (target_context or 0)
        }
    elif hint.state_bytes_per_token > 0:
        entry["state_bytes_per_token"] = hint.state_bytes_per_token

    estimator_nodes["depth_schedule"] = entry


def _build_estimator_nodes(
    labeled_nodes: list[tuple[str, NodeSpec]],
    registry: PluginRegistry = REGISTRY,
    *,
    target_context: int | None = None,
    state_multipliers: Mapping[str, int] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    estimator_nodes: dict[str, dict[str, Any]] = {}
    hint_errors: list[str] = []

    for label, node in labeled_nodes:
        entry: dict[str, Any] = {
            "precision": node.precision,
            "placement": node.placement,
        }
        for hint_key in _ESTIMATOR_HINT_KEYS:
            if hint_key in node.config:
                entry[hint_key] = node.config[hint_key]

        override = node.config.get("estimated_bytes")
        # A partial component override must not hide unprovided weight costs.
        has_weight_hint = "param_count" in node.config or (
            "weights" in override
            if isinstance(override, Mapping)
            else override is not None
        )
        has_state_hint = "state_bytes_per_token" in node.config or (
            isinstance(override, Mapping) and "state" in override
        )
        if not has_weight_hint or not has_state_hint:
            estimator = registry.get_estimator(node.kind, node.plugin)
            if estimator is not None:
                prec = node.precision.strip() if isinstance(node.precision, str) else ""
                try:
                    hint = estimator(node.config, prec)
                except ValueError as exc:
                    hint_errors.append(f"node {label!r}: {exc}")
                    estimator_nodes[label] = entry
                    continue
                if not has_weight_hint:
                    entry["param_count"] = hint.param_count
                if not has_state_hint:
                    if hint.fixed_state_bytes > 0:
                        if target_context is None and hint.state_bytes_per_token > 0:
                            hint_errors.append(
                                f"node {label!r}: target_context is required to combine "
                                "fixed_state_bytes and state_bytes_per_token"
                            )
                            estimator_nodes[label] = entry
                            continue
                        combined_state = hint.fixed_state_bytes + (
                            hint.state_bytes_per_token * (target_context or 0)
                        )
                        if isinstance(override, Mapping):
                            est_dict = dict(override)
                        elif override is not None:
                            est_dict = {"weights": override}
                        else:
                            est_dict = {}
                        est_dict["state"] = combined_state
                        entry["estimated_bytes"] = est_dict
                    else:
                        entry["state_bytes_per_token"] = hint.state_bytes_per_token
            elif isinstance(node.placement, str) and node.placement.strip():
                try:
                    is_cuda = normalize_placement(node.placement) == "cuda"
                except ValueError:
                    is_cuda = False
                if is_cuda:
                    if not has_weight_hint:
                        hint_errors.append(f"node {label!r} on CUDA lacks estimator hints")
                    if not has_state_hint:
                        try:
                            meta, _ = registry.get(node.kind, node.plugin)
                        except KeyError:
                            meta = None
                        if meta is not None and meta.state_scaling != "none":
                            hint_errors.append(
                                f"node {label!r} on CUDA with state_scaling={meta.state_scaling!r} "
                                "lacks state estimator hints"
                            )

        multiplier = 1 if state_multipliers is None else state_multipliers.get(label, 1)
        if multiplier > 1:
            est_override = entry.get("estimated_bytes")
            if isinstance(est_override, Mapping) and "state" in est_override:
                raw_state = est_override["state"]
                if (
                    not isinstance(raw_state, bool)
                    and isinstance(raw_state, (int, float))
                    and math.isfinite(raw_state)
                    and raw_state >= 0
                ):
                    est_copy = dict(est_override)
                    est_copy["state"] = float(raw_state) * multiplier
                    entry["estimated_bytes"] = est_copy
            elif "state_bytes_per_token" in entry:
                raw_spt = entry["state_bytes_per_token"]
                if (
                    not isinstance(raw_spt, bool)
                    and isinstance(raw_spt, (int, float))
                    and math.isfinite(raw_spt)
                    and raw_spt >= 0
                ):
                    entry["state_bytes_per_token"] = float(raw_spt) * multiplier

        estimator_nodes[label] = entry

    return estimator_nodes, hint_errors


def validate_graph_with_estimate(
    spec: GraphSpec,
    profile: HardwareProfile,
    *,
    mode: str = "eval",
    registry: PluginRegistry = REGISTRY,
) -> tuple[list[str], MemoryEstimate | None]:
    """Validate a GraphSpec against ``registry`` and ``profile`` and return its memory estimate."""
    errors, labeled_nodes = _validate_graph_static(
        spec,
        mode=mode,
        allow_cpu_offload=profile.allow_cpu_offload,
        registry=registry,
    )

    max_seq_len = spec.encoder.config.get("max_seq_len")
    if max_seq_len is None and (spec.encoder.kind, spec.encoder.plugin) == ("encoder", "byte"):
        max_seq_len = 8192
    if (
        isinstance(max_seq_len, int)
        and not isinstance(max_seq_len, bool)
        and max_seq_len > 0
        and max_seq_len < profile.target_context
    ):
        errors.append(
            f"encoder max_seq_len={max_seq_len} is less than profile {profile.id!r} "
            f"target_context={profile.target_context}"
        )

    state_multipliers = _compute_depth_schedule_state_multipliers(spec)
    estimator_nodes, hint_errors = _build_estimator_nodes(
        labeled_nodes,
        registry=registry,
        target_context=profile.target_context,
        state_multipliers=state_multipliers,
    )
    _add_depth_schedule_estimator_entry(
        spec,
        estimator_nodes,
        hint_errors,
        registry,
        target_context=profile.target_context,
    )
    errors.extend(hint_errors)
    if hint_errors:
        return errors, None

    estimate: MemoryEstimate | None = None
    try:
        estimate = estimate_graph_memory({"nodes": estimator_nodes}, profile)
    except ValueError as exc:
        errors.append(f"memory estimate failed: {exc}")
    else:
        if not estimate.fits:
            errors.append(
                f"estimated total VRAM {estimate.total_estimated_mib:.1f} MiB "
                f"exceeds profile {profile.id!r} budget {profile.vram_budget_mib} MiB "
                f"(weights={estimate.weights_mib:.1f}, state={estimate.state_mib:.1f}, "
                f"transient={estimate.transient_mib:.1f}, idle={estimate.idle_context_mib:.1f})"
            )

    return errors, estimate


def validate_graph(
    spec: GraphSpec,
    profile: HardwareProfile,
    *,
    mode: str = "eval",
    registry: PluginRegistry = REGISTRY,
) -> list[str]:
    """Validate a GraphSpec against ``registry`` and ``profile`` before allocation.

    Checks plugin existence, supported precisions, schedule node references,
    explicit precision/placement, ``SUPPORTED_LIVE_MODES``, ``allow_cpu_offload``,
    ``tied_from`` targets, and total-VRAM budget via ``estimate_graph_memory``.
    """
    errors, _ = validate_graph_with_estimate(spec, profile, mode=mode, registry=registry)
    return errors


def _strip_estimator_hints(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of plugin kwargs without memory-estimator hint keys."""
    return {k: v for k, v in config.items() if k not in _ESTIMATOR_HINT_KEYS}


def _module_distinct_params(module: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for param in module.parameters():
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        total += param.numel()
    return total


def _resolve_tied_parameter(
    spec: GraphSpec,
    encoder: nn.Module,
    nodes: nn.ModuleDict,
    memory: nn.Module | None,
    tied_from: str,
) -> nn.Parameter:
    resolved = _resolve_tied_source_node(spec, tied_from)
    if resolved is None:
        raise ValueError(f"tied_from references unknown path {tied_from!r}")
    root_label, _, attr_path = resolved
    if root_label == "encoder":
        obj: Any = encoder
    elif root_label == "memory":
        if memory is None:
            raise ValueError(f"tied_from {tied_from!r} requires memory module, but memory is None")
        obj = memory
    else:
        node_id = root_label.removeprefix("nodes.")
        obj = nodes[node_id]

    for attr in attr_path:
        if not hasattr(obj, attr):
            raise ValueError(
                f"tied_from path {tied_from!r}: attribute {attr!r} not found on {type(obj).__name__}"
            )
        obj = getattr(obj, attr)

    if not isinstance(obj, nn.Parameter):
        raise ValueError(
            f"tied_from path {tied_from!r} resolved to {type(obj).__name__}, expected nn.Parameter"
        )
    return obj


def _move_node(module: nn.Module, node_spec: NodeSpec) -> nn.Module:
    dtype = _PRECISION_TO_DTYPE[node_spec.precision.strip()]
    device = torch.device(node_spec.placement.strip())
    return module.to(device=device, dtype=dtype)


class ModularModel(nn.Module):
    """Dual-mode executable model assembled from a validated GraphSpec."""

    def __init__(
        self,
        *,
        spec: GraphSpec,
        encoder: nn.Module,
        nodes: nn.ModuleDict,
        depth_schedule: nn.Module,
        memory: nn.Module | None,
        readouts: nn.ModuleDict,
        mode: str = "eval",
    ) -> None:
        super().__init__()
        self.spec = spec
        self.encoder = encoder
        self.nodes = nodes
        self.depth_schedule = depth_schedule
        self.memory = memory
        self.readouts = readouts
        self._mode = mode
        self.last_aux_losses: dict[str, Tensor] = {}

    def forward(
        self,
        tokens: Tensor,
        state: CoreState | None = None,
        ctx: ExecContext | None = None,
    ) -> tuple[dict[str, Tensor], CoreState | None]:
        """Run parallel (``state=None``) or cached incremental execution."""
        if ctx is None:
            default_mode = "decode" if state is not None else self._mode
            ctx = ExecContext(mode=default_mode, seq_len=tokens.size(1))  # type: ignore[arg-type]

        if state is not None and ctx.mode != "decode":
            raise ValueError("CoreState can only be passed with ExecContext(mode='decode')")

        active_state = state
        if active_state is None and ctx.mode == "decode":
            active_state = CoreState()

        next_step: int | None = None
        if active_state is None:
            x, _ = self.encoder(tokens, None, ctx)
        else:
            x, enc_state = self.encoder(tokens, active_state, ctx)
            if isinstance(enc_state, int):
                next_step = enc_state
            elif enc_state is not active_state:
                active_state.set_node_state("encoder", enc_state)

        if hasattr(self.depth_schedule, "forward_nodes"):
            x, active_state = self.depth_schedule.forward_nodes(
                self.nodes, x, active_state, ctx
            )
        else:
            x, active_state = self.depth_schedule(x, active_state, ctx, nodes=self.nodes)

        if self.memory is not None:
            mem_state = None if active_state is None else active_state.node_state("memory")
            x, next_mem_state = self.memory(x, mem_state, ctx)
            if active_state is not None:
                active_state.set_node_state("memory", next_mem_state)

        outputs: dict[str, Tensor] = {}
        for readout_id, readout in self.readouts.items():
            ro_key = f"readouts.{readout_id}"
            ro_state = None if active_state is None else active_state.node_state(ro_key)
            ro_out, next_ro_state = readout(x, ro_state, ctx)
            if active_state is not None:
                active_state.set_node_state(ro_key, next_ro_state)
            for out_name, out_tensor in ro_out.items():
                if out_name in outputs:
                    raise ValueError(
                        f"Readout {readout_id!r} emitted duplicate output key {out_name!r}"
                    )
                outputs[out_name] = out_tensor

        if active_state is not None and next_step is not None:
            active_state.step = next_step

        aux_losses: dict[str, Tensor] = {}
        for node_id, node in self.nodes.items():
            aux = getattr(node, "last_aux_loss", None)
            if isinstance(aux, Tensor):
                aux_losses[f"nodes.{node_id}"] = aux
                node.last_aux_loss = None
        if self.memory is not None:
            mem_aux = getattr(self.memory, "last_aux_loss", None)
            if isinstance(mem_aux, Tensor):
                aux_losses["memory"] = mem_aux
                self.memory.last_aux_loss = None
        sched_aux = getattr(self.depth_schedule, "last_aux_loss", None)
        if isinstance(sched_aux, Tensor):
            aux_losses["depth_schedule"] = sched_aux
            self.depth_schedule.last_aux_loss = None
        if active_state is not None:
            for key, val in active_state.aux_losses.items():
                if isinstance(val, Tensor):
                    aux_losses[key] = val
        self.last_aux_losses = aux_losses

        return outputs, active_state

    def count_params(self) -> dict[str, int]:
        """Return distinct (shared counted once) and active_per_token parameter counts."""
        distinct = _module_distinct_params(self)

        steps: Sequence[str] = getattr(
            self.depth_schedule, "steps", self.spec.depth_schedule.get("steps", ())
        )
        raw_loops = getattr(self.depth_schedule, "loops", None)
        if raw_loops is None:
            raw_loops = getattr(self.depth_schedule, "max_loops", 1)
        loop_multiplier = (
            raw_loops
            if isinstance(raw_loops, int) and not isinstance(raw_loops, bool) and raw_loops > 0
            else 1
        )
        step_params = sum(_module_distinct_params(self.nodes[node_id]) for node_id in steps)
        active = _module_distinct_params(self.encoder)
        active += (_module_distinct_params(self.depth_schedule) + step_params) * loop_multiplier
        if self.memory is not None:
            active += _module_distinct_params(self.memory)
        for readout in self.readouts.values():
            active += _module_distinct_params(readout)

        return {"distinct": distinct, "active_per_token": active}


def build_model(
    spec: GraphSpec,
    *,
    mode: str = "eval",
    registry: PluginRegistry = REGISTRY,
    profile: HardwareProfile | None = None,
) -> ModularModel:
    """Validate ``spec`` before allocation and construct a ``ModularModel``."""
    if profile is not None:
        errors = validate_graph(spec, profile, mode=mode, registry=registry)
    else:
        errors, _ = _validate_graph_static(
            spec,
            mode=mode,
            allow_cpu_offload=True,
            registry=registry,
        )

    if errors:
        raise ValueError("Invalid GraphSpec:\n- " + "\n- ".join(errors))

    _, enc_factory = registry.get(spec.encoder.kind, spec.encoder.plugin)
    encoder = _move_node(enc_factory(**_strip_estimator_hints(spec.encoder.config)), spec.encoder)

    nodes = nn.ModuleDict()
    for node_id, node_spec in spec.nodes.items():
        _, factory = registry.get(node_spec.kind, node_spec.plugin)
        nodes[node_id] = _move_node(factory(**_strip_estimator_hints(node_spec.config)), node_spec)

    memory: nn.Module | None = None
    if spec.memory is not None:
        _, mem_factory = registry.get(spec.memory.kind, spec.memory.plugin)
        memory = _move_node(mem_factory(**_strip_estimator_hints(spec.memory.config)), spec.memory)

    sched_kind = spec.depth_schedule.get("kind", "depth")
    sched_plugin = spec.depth_schedule["plugin"]
    _, sched_factory = registry.get(sched_kind, sched_plugin)
    sched_kwargs = dict(spec.depth_schedule.get("config") or {})
    sched_kwargs["steps"] = list(spec.depth_schedule["steps"])
    depth_schedule = _move_node(sched_factory(**sched_kwargs), spec.encoder)

    readouts = nn.ModuleDict()
    for readout_id, readout_spec in spec.readouts.items():
        _, ro_factory = registry.get(readout_spec.kind, readout_spec.plugin)
        ro_kwargs = _strip_estimator_hints(readout_spec.config)
        tied_from = ro_kwargs.pop("tied_from", None)
        if tied_from is not None:
            ro_kwargs["tied_weight"] = _resolve_tied_parameter(
                spec, encoder, nodes, memory, tied_from.strip()
            )
        readouts[readout_id] = _move_node(ro_factory(**ro_kwargs), readout_spec)

    return ModularModel(
        spec=spec,
        encoder=encoder,
        nodes=nodes,
        depth_schedule=depth_schedule,
        memory=memory,
        readouts=readouts,
        mode=mode,
    )
