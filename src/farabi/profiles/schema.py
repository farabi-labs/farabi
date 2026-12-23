"""Hardware profile schema, YAML loader, and fail-loud precision/placement validator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_LIVE_MODES: frozenset[tuple[str, str, str]] = frozenset(
    (precision, placement_kind, mode)
    for precision in ("fp32", "bf16")
    for placement_kind in ("cuda", "cpu")
    for mode in ("train", "eval", "decode")
)


@dataclass(frozen=True)
class HardwareProfile:
    """Declarative hardware envelope for validation and total-VRAM budgeting."""

    id: str
    vram_total_mib: int
    torch_usable_mib: int | None
    idle_context_mib: int
    vram_budget_mib: int
    ram_gb: float
    target_context: int
    allow_cpu_offload: bool
    num_gpus: int = 1
    measured: bool = False


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_keys(data: dict[str, Any], where: Path) -> None:
    known = {f.name for f in fields(HardwareProfile)}
    unknown = sorted(set(data) - known)
    missing = sorted(known - set(data))
    if unknown or missing:
        raise ValueError(
            f"{where}: HardwareProfile has unknown keys {unknown} and missing keys {missing}"
        )


def load_profile(path: Path) -> HardwareProfile:
    """Load and validate a HardwareProfile YAML file."""
    file_path = Path(path)
    data = yaml.safe_load(file_path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{file_path}: profile file is not a mapping")

    data.setdefault("num_gpus", 1)
    data.setdefault("measured", False)
    _check_keys(data, file_path)

    profile_id = data["id"]
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise ValueError(f"{file_path}: id must be a non-empty string")

    vram_total_mib = data["vram_total_mib"]
    if not _is_int(vram_total_mib) or vram_total_mib <= 0:
        raise ValueError(f"{file_path}: vram_total_mib must be a positive int")

    torch_usable_mib = data["torch_usable_mib"]
    if torch_usable_mib is not None:
        if not _is_int(torch_usable_mib) or not (0 < torch_usable_mib <= vram_total_mib):
            raise ValueError(
                f"{file_path}: torch_usable_mib ({torch_usable_mib!r}) must be None or in (0, {vram_total_mib}]"
            )

    idle_context_mib = data["idle_context_mib"]
    if not _is_int(idle_context_mib) or idle_context_mib < 0:
        raise ValueError(f"{file_path}: idle_context_mib must be a non-negative int")

    vram_budget_mib = data["vram_budget_mib"]
    if not _is_int(vram_budget_mib) or not (0 < vram_budget_mib <= vram_total_mib):
        raise ValueError(
            f"{file_path}: vram_budget_mib ({vram_budget_mib!r}) must be in (0, {vram_total_mib}]"
        )

    ram_gb = data["ram_gb"]
    if not _is_number(ram_gb) or not math.isfinite(ram_gb) or ram_gb <= 0:
        raise ValueError(f"{file_path}: ram_gb must be a finite positive number")

    target_context = data["target_context"]
    if not _is_int(target_context) or target_context <= 0:
        raise ValueError(f"{file_path}: target_context must be a positive int")

    allow_cpu_offload = data["allow_cpu_offload"]
    if not isinstance(allow_cpu_offload, bool):
        raise ValueError(f"{file_path}: allow_cpu_offload must be a bool")

    num_gpus = data["num_gpus"]
    if not _is_int(num_gpus) or num_gpus < 1:
        raise ValueError(f"{file_path}: num_gpus must be an int >= 1")

    measured = data["measured"]
    if not isinstance(measured, bool):
        raise ValueError(f"{file_path}: measured must be a bool")

    return HardwareProfile(
        id=profile_id,
        vram_total_mib=vram_total_mib,
        torch_usable_mib=torch_usable_mib,
        idle_context_mib=idle_context_mib,
        vram_budget_mib=vram_budget_mib,
        ram_gb=float(ram_gb),
        target_context=target_context,
        allow_cpu_offload=allow_cpu_offload,
        num_gpus=num_gpus,
        measured=measured,
    )


def normalize_placement(placement: str) -> str:
    """Map device indices like 'cuda:0' -> 'cuda' and 'cpu:0' -> 'cpu'; leave others intact."""
    cleaned = placement.strip()
    if cleaned in ("cpu", "cpu:0"):
        return "cpu"
    if cleaned == "cuda":
        return "cuda"
    if cleaned.startswith("cuda:"):
        index = cleaned.removeprefix("cuda:")
        if index.isascii() and index.isdigit():
            return "cuda"
    return cleaned


def validate_precision_placement(
    nodes: dict[str, Any],
    mode: str,
    allow_cpu_offload: bool,
) -> list[str]:
    """Return human-readable validation errors for node (precision, placement, mode) tuples.

    Enforces no hidden defaults and fails loudly on unimplemented precisions
    (e.g. fp8, int8, nf4), unsupported placements (e.g. disk-paged, malformed
    cuda indices), and CPU offload when disallowed by the hardware profile.
    """
    errors: list[str] = []
    if not isinstance(nodes, Mapping):
        return [f"nodes must be a mapping, got {type(nodes).__name__}"]

    for node_id, node_cfg in nodes.items():
        if not isinstance(node_cfg, Mapping):
            errors.append(f"node {node_id!r}: expected mapping config, got {type(node_cfg).__name__}")
            continue

        precision = node_cfg.get("precision")
        placement = node_cfg.get("placement")

        precision_ok = isinstance(precision, str) and bool(precision.strip())
        placement_ok = isinstance(placement, str) and bool(placement.strip())

        if not precision_ok:
            errors.append(
                f"node {node_id!r}: missing or invalid 'precision' {precision!r} (no hidden default)"
            )
        if not placement_ok:
            errors.append(
                f"node {node_id!r}: missing or invalid 'placement' {placement!r} (no hidden default)"
            )
        if not (precision_ok and placement_ok):
            continue

        prec = precision.strip()
        raw_place = placement.strip()
        place_kind = normalize_placement(raw_place)
        spec_tuple = (prec, place_kind, mode)

        if place_kind == "cpu" and not allow_cpu_offload:
            errors.append(
                f"node {node_id!r}: tuple {spec_tuple} requires CPU offload, "
                "which is disallowed by allow_cpu_offload=False"
            )

        if spec_tuple not in SUPPORTED_LIVE_MODES:
            place_detail = f" (from placement {raw_place!r})" if raw_place != place_kind else ""
            errors.append(
                f"node {node_id!r}: unsupported live execution tuple {spec_tuple}{place_detail}; "
                "not implemented in Phase 1"
            )

    return errors
