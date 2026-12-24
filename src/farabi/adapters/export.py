"""Portable CPU-side graph package export and hardware retargeting."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict

import yaml
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from safetensors.torch import load_file, save_file

from farabi.adapters.package import validate_package_weights
from farabi.core.graph import build_model, load_graph_spec, save_graph_spec, validate_graph
from farabi.eval.provenance import collect_git_state
from farabi.plugins import register_builtin_plugins
from farabi.profiles import HardwareProfile


def _nodes(spec):
    yield spec.encoder
    yield from spec.nodes.values()
    if spec.memory is not None:
        yield spec.memory
    yield from spec.readouts.values()


def export_graph_package(
    src_dir: Path, *, out_dir: Path, target_profile: HardwareProfile,
    precision: str | None = None, placement: str | None = None,
    extra_files: Sequence[Path] = (),
) -> Path:
    """Validate a graph package and publish a new, independently loadable directory."""
    src = Path(src_dir).resolve()
    out = Path(out_dir).absolute()
    if out.is_symlink() or out.exists():
        raise FileExistsError(out)
    out = out.resolve()
    if out.is_relative_to(src) or src.is_relative_to(out):
        raise ValueError("Source and destination package directories overlap")

    register_builtin_plugins()
    spec = load_graph_spec(src / "graph.yaml")
    source_profile = spec.target_profile
    spec.target_profile = target_profile.id
    changed = False
    for node in _nodes(spec):
        if precision is not None:
            changed |= node.precision != precision
            node.precision = precision
        if placement is not None:
            node.placement = placement
    errors = validate_graph(spec, target_profile)
    if errors:
        raise ValueError("Invalid export graph: " + "; ".join(errors))

    cpu_spec = deepcopy(spec)
    for node in _nodes(cpu_spec):
        node.placement = "cpu"
    model = build_model(cpu_spec)
    weights = load_file(src / "model.safetensors", device="cpu")
    validate_package_weights(src, spec, model, weights)
    if changed:
        for name, param in model.named_parameters(remove_duplicate=False):
            if name in weights and weights[name].is_floating_point():
                weights[name] = weights[name].to(dtype=param.dtype)
    del model
    for name, readout in spec.readouts.items():
        if readout.config.get("tied_from"):
            weights.pop(f"readouts.{name}.weight", None)

    prov_file = src / "provenance.json"
    source = json.loads(prov_file.read_text()) if prov_file.exists() else {}
    if not isinstance(source, dict):
        raise ValueError("Expected a provenance JSON object")
    provenance = {**source, **collect_git_state(), "source_provenance": source,
                  "exported_from_profile": source_profile, "retargeted_to_profile": target_profile.id}
    for field in ("precision", "placement"):
        values = sorted({getattr(node, field) for node in _nodes(spec)})
        provenance[field] = values[0] if len(values) == 1 else values
    if changed:
        provenance.pop("parity", None)
    if changed and provenance.get("parity_passed") is True:
        provenance["parity_passed"] = None
    if spec.source_weights and "donor_id" in spec.source_weights:
        provenance.setdefault("donor_id", spec.source_weights["donor_id"])

    reserved = {"profile.yaml", "graph.yaml", "model.safetensors", "provenance.json", "card_summary.md"}
    assets = {}
    for path in [*src.glob("tokenizer*"), *src.glob("chat_template.jinja"), *map(Path, extra_files)]:
        if path.is_symlink():
            raise ValueError(f"Refusing linked package asset: {path.name}")
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.name in reserved or (path.name in assets and path.resolve() != assets[path.name]):
            raise ValueError(f"Duplicate export filename: {path.name}")
        assets[path.name] = path.resolve()

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "package"
        stage.mkdir()
        (stage / "profile.yaml").write_text(yaml.safe_dump(asdict(target_profile)))
        save_graph_spec(spec, stage / "graph.yaml")
        save_file(weights, stage / "model.safetensors")
        (stage / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        (stage / "card_summary.md").write_text(
            f"# {spec.id}\n\nExported from {source_profile} for {target_profile.id}.\n"
            f"\nSource parity result: {source.get('parity_passed')}.\n"
        )
        for name, path in assets.items():
            shutil.copyfile(path, stage / name)
        out.mkdir()  # Claim the destination exclusively before publishing the complete directory.
        try:
            stage.replace(out)
        except OSError:
            out.rmdir()
            raise
    return out
