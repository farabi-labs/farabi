"""HF-free loader for exported Farabi graph packages (graph.yaml + model.safetensors)."""

from __future__ import annotations

from pathlib import Path

from safetensors.torch import load_file
import torch

from farabi.core.graph import GraphSpec, ModularModel, build_model, load_graph_spec
from farabi.core.registry import REGISTRY, PluginRegistry
from farabi.plugins import register_builtin_plugins
from farabi.profiles import HardwareProfile


def load_graph_package(
    package_dir: Path,
    *,
    profile: HardwareProfile | None = None,
    mode: str = "eval",
    registry: PluginRegistry = REGISTRY,
) -> ModularModel:
    """Load a ``ModularModel`` from ``graph.yaml`` + ``model.safetensors`` without HF imports."""
    register_builtin_plugins(registry)
    pkg_path = Path(package_dir)
    spec_path = pkg_path / "graph.yaml"
    weights_path = pkg_path / "model.safetensors"

    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing graph spec: {spec_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing safetensors weights: {weights_path}")

    spec = load_graph_spec(spec_path)
    model = build_model(spec, mode=mode, registry=registry, profile=profile)

    loaded = load_file(str(weights_path), device="cpu")
    validate_package_weights(pkg_path, spec, model, loaded)

    # Load directly from CPU tensors into pre-allocated model parameters/buffers
    # to avoid staging a full second copy of all weights on CUDA.
    with torch.no_grad():
        model.load_state_dict(loaded, strict=False)
    if mode == "train":
        model.train()
    else:
        model.eval()
    return model


def validate_package_weights(pkg_path: Path, spec: GraphSpec, model: ModularModel,
                             loaded: dict[str, torch.Tensor]) -> None:
    """Verify tensor names, shapes and optional tied duplicates before loading or export."""
    model_sd = model.state_dict()
    expected_keys = set(model_sd.keys())

    tied_key_to_source: dict[str, str] = {}
    for readout_id, readout_spec in spec.readouts.items():
        tied_from = readout_spec.config.get("tied_from")
        if isinstance(tied_from, str) and tied_from.strip():
            tied_key_to_source[f"readouts.{readout_id}.weight"] = tied_from.strip()

    optional_tied_keys = set(tied_key_to_source.keys())
    loaded_keys = set(loaded.keys())

    unexpected = sorted(loaded_keys - expected_keys)
    missing = sorted((expected_keys - optional_tied_keys) - loaded_keys)
    errors: list[str] = []
    if unexpected:
        errors.append(f"unexpected keys: {unexpected}")
    if missing:
        errors.append(f"missing required keys: {missing}")

    shape_errors: list[str] = []
    for key in sorted(loaded_keys & expected_keys):
        actual_shape = tuple(loaded[key].shape)
        expected_shape = tuple(model_sd[key].shape)
        if actual_shape != expected_shape:
            shape_errors.append(f"{key}: got shape {actual_shape}, expected {expected_shape}")
    if shape_errors:
        errors.append(f"shape mismatches: {shape_errors}")

    if errors:
        raise ValueError(f"Failed to load package {pkg_path}: " + "; ".join(errors))

    for tied_key, src_key in tied_key_to_source.items():
        if tied_key in loaded and src_key in loaded:
            if not torch.equal(loaded[tied_key], loaded[src_key]):
                raise ValueError(
                    f"Tied weight mismatch in {pkg_path}: {tied_key!r} differs from {src_key!r}"
                )
