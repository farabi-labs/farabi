"""Equal-budget scratch comparison runner for declarative GraphSpec configs."""

from __future__ import annotations

from collections.abc import Sequence
import copy
import json
from pathlib import Path
from typing import Any

from farabi.core.graph import GraphSpec, NodeSpec, load_graph_spec
from farabi.gpu.meter import tokens_per_second
from farabi.gpu.profile import hardware_profile
from farabi.plugins import register_builtin_plugins
from farabi.profiles import HardwareProfile
from farabi.train.scratch import ScratchConfig, train_graph_scratch

_ALLOWED_PRECISIONS = ("fp32", "bf16")


def _placement_for_device(device: str) -> str:
    cleaned = device.strip()
    if cleaned == "cuda":
        return "cuda:0"
    return cleaned


def _clone_node_override(node: NodeSpec, *, precision: str, placement: str) -> NodeSpec:
    return NodeSpec(
        plugin=node.plugin,
        kind=node.kind,
        config=copy.deepcopy(node.config),
        precision=precision,  # type: ignore[arg-type]
        placement=placement,  # type: ignore[arg-type]
    )


def _clone_spec_with_override(spec: GraphSpec, *, precision: str, placement: str) -> GraphSpec:
    return GraphSpec(
        schema_version=spec.schema_version,
        id=spec.id,
        description=spec.description,
        license=spec.license,
        origin=spec.origin,
        target_profile=spec.target_profile,
        encoder=_clone_node_override(spec.encoder, precision=precision, placement=placement),
        nodes={
            node_id: _clone_node_override(node, precision=precision, placement=placement)
            for node_id, node in spec.nodes.items()
        },
        depth_schedule=copy.deepcopy(spec.depth_schedule),
        memory=(
            None
            if spec.memory is None
            else _clone_node_override(spec.memory, precision=precision, placement=placement)
        ),
        readouts={
            ro_id: _clone_node_override(ro, precision=precision, placement=placement)
            for ro_id, ro in spec.readouts.items()
        },
        source_weights=copy.deepcopy(spec.source_weights),
    )


def compare_scratch_graphs(
    graph_paths: Sequence[Path],
    *,
    profile: HardwareProfile,
    data_path: Path,
    max_steps: int,
    max_minutes: float,
    seq_len: int,
    batch_size: int,
    seed: int,
    device: str,
    precision: str | None = None,
    card_dir: Path | None = None,
    out_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Train each GraphSpec from scratch at equal budget and return comparison metrics.

    When ``precision`` is provided, each loaded ``GraphSpec`` is cloned with uniform
    ``precision`` and ``placement`` matching ``device`` (e.g., ``precision="fp32"``
    with ``device="cuda"`` -> ``placement="cuda:0"`` for AdamW update safety).
    """
    if not graph_paths:
        raise ValueError("graph_paths must be non-empty")
    if precision is not None and precision not in _ALLOWED_PRECISIONS:
        raise ValueError(
            f"Unsupported precision {precision!r}; expected one of {_ALLOWED_PRECISIONS}"
        )

    register_builtin_plugins()
    placement = _placement_for_device(device)
    rows: list[dict[str, Any]] = []

    for raw_path in graph_paths:
        spec = load_graph_spec(Path(raw_path))
        if precision is not None:
            spec = _clone_spec_with_override(spec, precision=precision, placement=placement)

        card_path = Path(card_dir) / spec.id / "card.yaml" if card_dir is not None else None
        cfg = ScratchConfig(
            seq_len=seq_len,
            batch_size=batch_size,
            max_steps=max_steps,
            max_minutes=max_minutes,
            seed=seed,
            data_path=Path(data_path),
            device=device,
        )
        result = train_graph_scratch(spec, cfg, profile=profile, card_path=card_path)
        rows.append(
            {
                "graph_id": spec.id,
                "distinct_params": result.distinct_params,
                "active_per_token": result.active_params,
                "val_loss": result.val_loss,
                "steps": result.steps,
                "wall_seconds": result.wall_seconds,
                "monotonic_seconds": result.monotonic_seconds,
                "peak_vram_mib": result.peak_vram_mib,
                "tokens_per_s": tokens_per_second(
                    result.steps * batch_size * seq_len, result.monotonic_seconds
                ),
                "kernel_backends": result.kernel_backends,
                "hardware": hardware_profile(),
            }
        )

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    return rows
