"""Tests for GraphSpec YAML schema, validation, ModularModel, and dual-mode parity."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import yaml

from farabi.core.contracts import ExecContext, PluginMeta
from farabi.core.graph import (
    GraphSpec,
    NodeSpec,
    build_model,
    load_graph_spec,
    save_graph_spec,
    validate_graph,
)
from farabi.core.registry import PluginRegistry
from farabi.core.state import CoreState
from farabi.plugins import register_builtin_plugins
from farabi.profiles import HardwareProfile, load_profile

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_YAML = REPO_ROOT / "configs" / "graphs" / "micro-transformer-baseline.yaml"
PROFILE_8GB = REPO_ROOT / "profiles" / "8gb-laptop.yaml"


def _make_tiny_spec(
    *,
    vocab_size: int = 64,
    d_model: int = 64,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    precision: str = "fp32",
    placement: str = "cpu",
    tied: bool = True,
    shared_layers: bool = False,
) -> GraphSpec:
    encoder = NodeSpec(
        plugin="byte",
        kind="encoder",
        config={"vocab_size": vocab_size, "d_model": d_model, "max_seq_len": 8192},
        precision=precision,
        placement=placement,
    )
    if shared_layers:
        nodes = {
            "attn_0": NodeSpec(
                plugin="softmax_attn",
                kind="mixer",
                config={
                    "d_model": d_model,
                    "n_heads": n_heads,
                    "n_kv_heads": n_kv_heads,
                    "bias": False,
                },
                precision=precision,
                placement=placement,
            ),
            "mlp_0": NodeSpec(
                plugin="mlp",
                kind="channel",
                config={"d_model": d_model, "expansion": 2, "activation": "gelu"},
                precision=precision,
                placement=placement,
            ),
        }
        steps = ["attn_0", "mlp_0", "attn_0", "mlp_0"]
    else:
        nodes = {
            "attn_0": NodeSpec(
                plugin="softmax_attn",
                kind="mixer",
                config={
                    "d_model": d_model,
                    "n_heads": n_heads,
                    "n_kv_heads": n_kv_heads,
                    "bias": False,
                },
                precision=precision,
                placement=placement,
            ),
            "mlp_0": NodeSpec(
                plugin="mlp",
                kind="channel",
                config={"d_model": d_model, "expansion": 2, "activation": "gelu"},
                precision=precision,
                placement=placement,
            ),
            "attn_1": NodeSpec(
                plugin="softmax_attn",
                kind="mixer",
                config={
                    "d_model": d_model,
                    "n_heads": n_heads,
                    "n_kv_heads": n_kv_heads,
                    "bias": False,
                },
                precision=precision,
                placement=placement,
            ),
            "mlp_1": NodeSpec(
                plugin="mlp",
                kind="channel",
                config={"d_model": d_model, "expansion": 2, "activation": "gelu"},
                precision=precision,
                placement=placement,
            ),
        }
        steps = ["attn_0", "mlp_0", "attn_1", "mlp_1"]

    lm_head_cfg: dict[str, object] = {"d_model": d_model, "vocab_size": vocab_size}
    if tied:
        lm_head_cfg["tied_from"] = "encoder.embed.weight"

    return GraphSpec(
        schema_version=1,
        id="tiny-test",
        description="Tiny graph for unit tests",
        license="MIT",
        origin="scratch",
        target_profile="8gb-laptop",
        encoder=encoder,
        nodes=nodes,
        depth_schedule={"plugin": "sequential", "steps": steps},
        memory=None,
        readouts={
            "lm_head": NodeSpec(
                plugin="lm_head",
                kind="readout",
                config=lm_head_cfg,
                precision=precision,
                placement=placement,
            )
        },
    )


def _fresh_registry() -> PluginRegistry:
    return register_builtin_plugins(PluginRegistry())


def test_graph_spec_round_trip_yaml(tmp_path: Path) -> None:
    spec = load_graph_spec(BASELINE_YAML)
    out_path = tmp_path / "nested" / "round_trip.yaml"
    save_graph_spec(spec, out_path)
    reloaded = load_graph_spec(out_path)

    assert reloaded.to_dict() == spec.to_dict()
    assert reloaded.schema_version == 1
    assert reloaded.origin == "scratch"
    assert reloaded.target_profile == "8gb-laptop"

    profile = load_profile(PROFILE_8GB)
    registry = _fresh_registry()
    errors = validate_graph(spec, profile, mode="eval", registry=registry)
    assert errors == [], f"Baseline YAML failed validation: {errors}"


def test_graph_missing_precision_or_bad_node_ref_fails_validation(tmp_path: Path) -> None:
    registry = _fresh_registry()
    profile = load_profile(PROFILE_8GB)

    # 1. Missing precision via YAML load on a body node.
    raw = _make_tiny_spec().to_dict()
    del raw["nodes"]["attn_0"]["precision"]
    bad_yaml = tmp_path / "missing_precision.yaml"
    bad_yaml.write_text(yaml.safe_dump(raw), encoding="utf-8")
    spec_missing_prec = load_graph_spec(bad_yaml)
    errors = validate_graph(spec_missing_prec, profile, mode="eval", registry=registry)
    assert any("precision" in e for e in errors)
    with pytest.raises(ValueError, match="precision"):
        build_model(spec_missing_prec, mode="eval", registry=registry, profile=profile)

    # 2. Missing precision on encoder.
    spec_bad_enc = _make_tiny_spec()
    spec_bad_enc.encoder.precision = ""  # type: ignore[assignment]
    errors_enc = validate_graph(spec_bad_enc, profile, mode="eval", registry=registry)
    assert any("encoder" in e and "precision" in e for e in errors_enc)

    # 3. Missing precision on readout.
    spec_bad_ro = _make_tiny_spec()
    spec_bad_ro.readouts["lm_head"].precision = None  # type: ignore[assignment]
    errors_ro = validate_graph(spec_bad_ro, profile, mode="eval", registry=registry)
    assert any("lm_head" in e and "precision" in e for e in errors_ro)

    # 4. Missing placement.
    spec_bad_place = _make_tiny_spec()
    spec_bad_place.nodes["mlp_0"].placement = ""
    errors_place = validate_graph(spec_bad_place, profile, mode="eval", registry=registry)
    assert any("placement" in e for e in errors_place)

    # 5. Unknown node reference in depth_schedule.steps.
    spec_bad_ref = _make_tiny_spec()
    spec_bad_ref.depth_schedule["steps"] = ["attn_0", "does_not_exist"]
    errors_ref = validate_graph(spec_bad_ref, profile, mode="eval", registry=registry)
    assert any("does_not_exist" in e for e in errors_ref)

    # 6. build_model fails before allocating any plugin weights even when profile=None.
    calls = 0

    class _SpyModule(torch.nn.Module):
        def __init__(self, **kwargs: object) -> None:
            nonlocal calls
            super().__init__()
            calls += 1

    spy_registry = PluginRegistry()
    register_builtin_plugins(spy_registry)
    spy_registry.register(
        PluginMeta(
            name="spy",
            kind="mixer",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32",),
        ),
        _SpyModule,
    )
    spec_no_alloc = copy.deepcopy(_make_tiny_spec())
    spec_no_alloc.nodes["attn_0"] = NodeSpec(
        plugin="spy",
        kind="mixer",
        config={},
        precision="fp32",
        placement="cpu",
    )
    spec_no_alloc.depth_schedule["steps"].append("missing_node")
    with pytest.raises(ValueError, match="missing_node"):
        build_model(spec_no_alloc, mode="eval", registry=spy_registry, profile=None)
    assert calls == 0


def test_validate_graph_enforces_live_modes_cpu_offload_and_memory_budget() -> None:
    registry = _fresh_registry()
    no_offload_profile = HardwareProfile(
        id="gpu-only",
        vram_total_mib=8192,
        torch_usable_mib=8000,
        idle_context_mib=550,
        vram_budget_mib=7500,
        ram_gb=16.0,
        target_context=1024,
        allow_cpu_offload=False,
    )

    cpu_spec = _make_tiny_spec(precision="fp32", placement="cpu")
    errors = validate_graph(cpu_spec, no_offload_profile, mode="eval", registry=registry)
    assert any("offload" in e.lower() for e in errors)

    nf4_spec = _make_tiny_spec(precision="nf4", placement="cuda:0")
    errors_nf4 = validate_graph(nf4_spec, no_offload_profile, mode="eval", registry=registry)
    assert any("nf4" in e for e in errors_nf4)

    disk_spec = _make_tiny_spec(precision="fp32", placement="disk-paged")
    errors_disk = validate_graph(disk_spec, no_offload_profile, mode="eval", registry=registry)
    assert any("disk-paged" in e for e in errors_disk)

    bad_plugin_spec = _make_tiny_spec()
    bad_plugin_spec.nodes["attn_0"].plugin = "nonexistent_mixer"
    errors_plug = validate_graph(bad_plugin_spec, no_offload_profile, mode="eval", registry=registry)
    assert any("nonexistent_mixer" in e for e in errors_plug)

    tight_profile = HardwareProfile(
        id="tiny",
        vram_total_mib=1024,
        torch_usable_mib=1024,
        idle_context_mib=550,
        vram_budget_mib=600,
        ram_gb=16.0,
        target_context=128,
        allow_cpu_offload=True,
    )
    huge_spec = _make_tiny_spec(precision="fp32", placement="cuda:0")
    huge_spec.nodes["attn_0"].config["param_count"] = 20_000_000  # ~76 MiB fp32 -> total > 600 MiB
    errors_mem = validate_graph(huge_spec, tight_profile, mode="eval", registry=registry)
    assert any("budget" in e.lower() or "fit" in e.lower() or "vram" in e.lower() for e in errors_mem)


def test_modular_model_full_vs_incremental_decode_parity() -> None:
    torch.manual_seed(42)
    registry = _fresh_registry()
    profile = load_profile(PROFILE_8GB)
    spec = _make_tiny_spec(
        vocab_size=64,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        precision="fp32",
        placement="cpu",
        tied=True,
    )
    model = build_model(spec, mode="eval", registry=registry, profile=profile)
    model.eval()

    # Verify tied_from actually binds the exact same Parameter object.
    assert model.readouts["lm_head"].weight is model.encoder.embed.weight

    tokens = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        full_out, full_state = model(tokens, state=None, ctx=ExecContext("eval", seq_len=10))
        assert full_state is None
        full_logits = full_out["logits"]

        # Prefill 4 tokens (with state=None in decode mode should allocate CoreState).
        prefill_out, state = model(
            tokens[:, :4], state=None, ctx=ExecContext("decode", seq_len=4)
        )
        assert isinstance(state, CoreState)
        assert state.step == 4
        chunks = [prefill_out["logits"]]

        # Incremental decode 6 single tokens.
        for t in range(4, 10):
            step_out, state = model(
                tokens[:, t : t + 1], state=state, ctx=ExecContext("decode", seq_len=1)
            )
            assert state is not None
            assert state.step == t + 1
            chunks.append(step_out["logits"])

        inc_logits = torch.cat(chunks, dim=1)

    assert full_logits.shape == (2, 10, 64)
    assert inc_logits.shape == (2, 10, 64)
    assert torch.allclose(full_logits, inc_logits, atol=1e-5, rtol=1e-5)


def test_shared_node_counts_distinct_once_and_active_twice() -> None:
    registry = _fresh_registry()
    profile = load_profile(PROFILE_8GB)
    spec = _make_tiny_spec(
        vocab_size=64,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        precision="fp32",
        placement="cpu",
        tied=False,
        shared_layers=True,
    )
    model = build_model(spec, mode="eval", registry=registry, profile=profile)
    counts = model.count_params()

    attn_params = sum(p.numel() for p in model.nodes["attn_0"].parameters())
    mlp_params = sum(p.numel() for p in model.nodes["mlp_0"].parameters())
    assert counts["active_per_token"] - counts["distinct"] == attn_params + mlp_params
    assert counts["active_per_token"] > counts["distinct"]

    # Non-shared, untied graph has distinct == active_per_token.
    unshared_spec = _make_tiny_spec(tied=False, shared_layers=False)
    unshared_model = build_model(unshared_spec, mode="eval", registry=registry, profile=profile)
    unshared_counts = unshared_model.count_params()
    assert unshared_counts["distinct"] == unshared_counts["active_per_token"]


def test_logits_to_keep_matches_last_token_logits() -> None:
    torch.manual_seed(7)
    registry = _fresh_registry()
    profile = load_profile(PROFILE_8GB)
    spec = _make_tiny_spec(precision="fp32", placement="cpu", tied=True)
    model = build_model(spec, mode="eval", registry=registry, profile=profile)
    model.eval()

    tokens = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        full_out, _ = model(tokens, state=None, ctx=ExecContext("eval", seq_len=10))
        last_out, _ = model(
            tokens, state=None, ctx=ExecContext("eval", seq_len=10, logits_to_keep=1)
        )

    assert last_out["logits"].shape == (2, 1, 64)
    assert torch.allclose(last_out["logits"], full_out["logits"][:, -1:, :], atol=1e-5, rtol=1e-5)


def test_build_model_strips_estimator_hints_and_runs_forward() -> None:
    registry = _fresh_registry()
    profile = load_profile(PROFILE_8GB)
    spec = _make_tiny_spec(precision="fp32", placement="cpu", tied=True)
    spec.encoder.config["param_count"] = 4096
    spec.nodes["attn_0"].config["param_count"] = 16384
    spec.nodes["attn_0"].config["state_bytes_per_token"] = 256
    spec.nodes["attn_0"].config["transient_bytes_per_token"] = 128
    spec.nodes["mlp_0"].config["estimated_bytes"] = {"weights": 65536, "state": 0, "transient": 0}
    spec.readouts["lm_head"].config["param_count"] = 64

    model = build_model(spec, mode="eval", registry=registry, profile=profile)
    tokens = torch.randint(0, 64, (2, 6))
    with torch.no_grad():
        out, state = model(tokens, state=None, ctx=ExecContext("eval", seq_len=6))
    assert state is None
    assert out["logits"].shape == (2, 6, 64)


def test_validate_graph_rejects_mixed_precision_or_placement() -> None:
    registry = _fresh_registry()
    profile = load_profile(PROFILE_8GB)

    # Mixed precision (bf16 vs fp32).
    mixed_prec = _make_tiny_spec(precision="fp32", placement="cpu", tied=False)
    mixed_prec.nodes["attn_0"].precision = "bf16"
    errors_prec = validate_graph(mixed_prec, profile, mode="eval", registry=registry)
    assert any("mixed" in e.lower() and "phase 1" in e.lower() for e in errors_prec)
    with pytest.raises(ValueError, match="mixed"):
        build_model(mixed_prec, mode="eval", registry=registry, profile=profile)

    # Mixed placement (cuda:0 vs cpu).
    mixed_place = _make_tiny_spec(precision="bf16", placement="cuda:0", tied=False)
    mixed_place.nodes["mlp_0"].placement = "cpu"
    errors_place = validate_graph(mixed_place, profile, mode="eval", registry=registry)
    assert any("mixed" in e.lower() and "phase 1" in e.lower() for e in errors_place)
    with pytest.raises(ValueError, match="mixed"):
        build_model(mixed_place, mode="eval", registry=registry, profile=profile)


def test_depth_schedule_config_null_and_invalid_type() -> None:
    registry = _fresh_registry()
    profile = load_profile(PROFILE_8GB)

    spec_null = _make_tiny_spec(precision="fp32", placement="cpu", tied=True)
    spec_null.depth_schedule["config"] = None
    assert validate_graph(spec_null, profile, mode="eval", registry=registry) == []
    model = build_model(spec_null, mode="eval", registry=registry, profile=profile)
    out, _ = model(torch.randint(0, 64, (1, 4)))
    assert out["logits"].shape == (1, 4, 64)

    spec_bad = _make_tiny_spec(precision="fp32", placement="cpu", tied=True)
    spec_bad.depth_schedule["config"] = "not-a-mapping"
    errors = validate_graph(spec_bad, profile, mode="eval", registry=registry)
    assert any("depth_schedule.config" in e for e in errors)


def test_baseline_graph_estimates_nonzero_weights_and_state() -> None:
    from farabi.core.graph import validate_graph_with_estimate

    spec = load_graph_spec(BASELINE_YAML)
    profile = load_profile(PROFILE_8GB)
    registry = _fresh_registry()

    errors, estimate = validate_graph_with_estimate(spec, profile, mode="eval", registry=registry)
    assert errors == []
    assert estimate is not None
    assert estimate.fits is True
    assert estimate.weights_mib > 0.0
    assert estimate.state_mib > 0.0

    # Inferred weights match distinct params plus the non-persistent ByteEncoder pe buffer.
    # Build on CPU so this non-gpu test passes on GPU-less CI runners.
    cpu_spec = load_graph_spec(BASELINE_YAML)
    cpu_spec.encoder.placement = "cpu"
    for node in cpu_spec.nodes.values():
        node.placement = "cpu"
    if cpu_spec.memory is not None:
        cpu_spec.memory.placement = "cpu"
    for readout in cpu_spec.readouts.values():
        readout.placement = "cpu"
    model = build_model(cpu_spec, mode="eval", registry=registry, profile=profile)
    distinct = model.count_params()["distinct"]
    pe_elements = spec.encoder.config["max_seq_len"] * spec.encoder.config["d_model"]
    expected_weights_mib = ((distinct + pe_elements) * 2.0) / (1024 * 1024)
    assert estimate.weights_mib == pytest.approx(expected_weights_mib, rel=1e-6)


def test_validate_graph_rejects_encoder_max_seq_len_below_target_context() -> None:
    from farabi.core.graph import validate_graph_with_estimate

    spec = load_graph_spec(BASELINE_YAML)
    profile_16gb = load_profile(Path(__file__).resolve().parents[2] / "profiles" / "16gb-consumer.yaml")
    registry = _fresh_registry()

    errors, _ = validate_graph_with_estimate(spec, profile_16gb, mode="eval", registry=registry)
    assert any("max_seq_len" in e and "target_context" in e for e in errors)

    # Omitted max_seq_len defaults to 8192 for encoder/byte and must still fail 16384 target_context.
    spec.encoder.config.pop("max_seq_len")
    errors_default, _ = validate_graph_with_estimate(spec, profile_16gb, mode="eval", registry=registry)
    assert any("max_seq_len" in e and "target_context" in e for e in errors_default)


def test_unhinted_large_cuda_graph_fails_vram_budget() -> None:
    from farabi.core.graph import validate_graph_with_estimate

    d_model = 4096
    n_layers = 16
    vocab_size = 128256
    nodes: dict[str, NodeSpec] = {}
    steps: list[str] = []
    for i in range(n_layers):
        attn_id = f"attn_{i}"
        mlp_id = f"mlp_{i}"
        nodes[attn_id] = NodeSpec(
            plugin="softmax_attn",
            kind="mixer",
            config={"d_model": d_model, "n_heads": 32, "n_kv_heads": 8, "bias": False},
            precision="bf16",
            placement="cuda:0",
        )
        nodes[mlp_id] = NodeSpec(
            plugin="mlp",
            kind="channel",
            config={"d_model": d_model, "expansion": 4, "activation": "swiglu"},
            precision="bf16",
            placement="cuda:0",
        )
        steps.extend([attn_id, mlp_id])

    spec = GraphSpec(
        schema_version=1,
        id="huge-unhinted",
        description="~4.5B bf16 graph with no explicit estimator hints",
        license="MIT",
        origin="scratch",
        target_profile="8gb-laptop",
        encoder=NodeSpec(
            plugin="byte",
            kind="encoder",
            config={"vocab_size": vocab_size, "d_model": d_model, "max_seq_len": 8192},
            precision="bf16",
            placement="cuda:0",
        ),
        nodes=nodes,
        depth_schedule={"plugin": "sequential", "steps": steps},
        memory=None,
        readouts={
            "lm_head": NodeSpec(
                plugin="lm_head",
                kind="readout",
                config={
                    "d_model": d_model,
                    "vocab_size": vocab_size,
                    "tied_from": "encoder.embed.weight",
                },
                precision="bf16",
                placement="cuda:0",
            )
        },
    )
    profile = load_profile(PROFILE_8GB)
    registry = _fresh_registry()

    errors, estimate = validate_graph_with_estimate(spec, profile, mode="eval", registry=registry)
    assert estimate is not None
    assert estimate.fits is False
    assert estimate.weights_mib > 8000.0
    assert any("vram" in e.lower() or "budget" in e.lower() for e in errors)


@pytest.mark.parametrize("override", [None, {}, {"state": 128}, {"transient": 128}])
def test_partial_estimator_override_preserves_inferred_weights(override) -> None:
    from farabi.core.graph import validate_graph_with_estimate

    registry = _fresh_registry()
    profile = load_profile(PROFILE_8GB)
    spec = _make_tiny_spec(precision="bf16", placement="cuda:0", tied=True)
    errors, baseline = validate_graph_with_estimate(spec, profile, registry=registry)
    assert errors == []
    assert baseline is not None
    spec.nodes["attn_0"].config["estimated_bytes"] = override
    errors, estimate = validate_graph_with_estimate(spec, profile, registry=registry)
    assert errors == []
    assert estimate is not None
    assert estimate.weights_mib == baseline.weights_mib


@pytest.mark.parametrize("override", ["absent", None, {}, {"state": 128}, {"transient": 128}])
def test_unknown_cuda_plugin_without_hints_fails_loudly(override) -> None:
    from farabi.core.graph import validate_graph_with_estimate

    class _CustomMixer(torch.nn.Module):
        def __init__(self, d_model: int = 32) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(d_model, d_model)

        def forward(self, x: torch.Tensor, state: object, ctx: ExecContext):
            return self.proj(x), state

    registry = _fresh_registry()
    registry.register(
        PluginMeta(
            name="custom_mixer",
            kind="mixer",
            version="0.1.0",
            state_scaling="O(1)",
            supported_precisions=("bf16", "fp32"),
        ),
        _CustomMixer,
    )
    spec = _make_tiny_spec(precision="bf16", placement="cuda:0", tied=True)
    spec.nodes["attn_0"] = NodeSpec(
        plugin="custom_mixer",
        kind="mixer",
        config={"d_model": 64},
        precision="bf16",
        placement="cuda:0",
    )
    profile = load_profile(PROFILE_8GB)

    if override != "absent":
        spec.nodes["attn_0"].config["estimated_bytes"] = override

    errors, estimate = validate_graph_with_estimate(spec, profile, mode="eval", registry=registry)
    assert estimate is None
    assert any("lacks estimator hints" in e and "nodes.attn_0" in e for e in errors)


def _register_custom_mixer(registry: PluginRegistry, state_scaling: str) -> None:
    class _CustomMixer(torch.nn.Module):
        def __init__(self, d_model: int = 32) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(d_model, d_model)

        def forward(self, x: torch.Tensor, state: object, ctx: ExecContext):
            return self.proj(x), state

    registry.register(
        PluginMeta(
            name="custom_mixer",
            kind="mixer",
            version="0.1.0",
            state_scaling=state_scaling,  # type: ignore[arg-type]
            supported_precisions=("bf16", "fp32"),
        ),
        _CustomMixer,
    )


@pytest.mark.parametrize("state_scaling", ["O(T)", "O(W)", "O(1)"])
@pytest.mark.parametrize(
    "hints",
    [
        {"param_count": 4096},
        {"estimated_bytes": {"weights": 8192}},
        {"estimated_bytes": 8192},
        {"estimated_bytes": {"weights": 8192, "transient": 512}},
        {"estimated_bytes": {"weights": 0}},
    ],
)
def test_stateful_unknown_cuda_plugin_without_state_hint_fails_loudly(
    state_scaling: str, hints: dict
) -> None:
    from farabi.core.graph import validate_graph_with_estimate

    registry = _fresh_registry()
    _register_custom_mixer(registry, state_scaling)
    spec = _make_tiny_spec(precision="bf16", placement="cuda:0", tied=True)
    spec.nodes["attn_0"] = NodeSpec(
        plugin="custom_mixer",
        kind="mixer",
        config={"d_model": 64, **hints},
        precision="bf16",
        placement="cuda:0",
    )
    profile = load_profile(PROFILE_8GB)

    errors, estimate = validate_graph_with_estimate(spec, profile, mode="eval", registry=registry)
    assert estimate is None
    assert any(
        "lacks state estimator hints" in e
        and "nodes.attn_0" in e
        and state_scaling in e
        for e in errors
    )


@pytest.mark.parametrize(
    "state_scaling,hints,expected_state_mib",
    [
        ("none", {"param_count": 4096}, 0.0),
        ("O(1)", {"param_count": 4096, "state_bytes_per_token": 0}, 0.0),
        ("O(T)", {"estimated_bytes": {"weights": 8192, "state": 0}}, 0.0),
        ("O(T)", {"estimated_bytes": {"weights": 8192, "state": 1024 * 1024}}, 1.0),
    ],
)
def test_unknown_cuda_plugin_with_explicit_state_or_stateless_passes(
    state_scaling: str, hints: dict, expected_state_mib: float
) -> None:
    from farabi.core.graph import validate_graph_with_estimate

    registry = _fresh_registry()
    _register_custom_mixer(registry, state_scaling)
    spec = _make_tiny_spec(precision="bf16", placement="cuda:0", tied=True)
    spec.nodes["attn_0"] = NodeSpec(
        plugin="custom_mixer",
        kind="mixer",
        config={"d_model": 64, **hints},
        precision="bf16",
        placement="cuda:0",
    )
    profile = load_profile(PROFILE_8GB)

    errors, estimate = validate_graph_with_estimate(spec, profile, mode="eval", registry=registry)
    assert errors == []
    assert estimate is not None
    assert estimate.fits is True
    # attn_1 contributes 1.0 MiB of bf16 KV state at target_context=8192.
    assert estimate.state_mib == pytest.approx(1.0 + expected_state_mib)


def test_unregistered_cuda_plugin_and_malformed_placement_do_not_crash_hint_check() -> None:
    from farabi.core.graph import validate_graph_with_estimate

    registry = _fresh_registry()
    spec = _make_tiny_spec(precision="bf16", placement="cuda:0", tied=True)
    spec.nodes["attn_0"] = NodeSpec(
        plugin="missing_mixer",
        kind="mixer",
        config={"d_model": 64},
        precision="bf16",
        placement="cuda:0",
    )
    profile = load_profile(PROFILE_8GB)

    errors, estimate = validate_graph_with_estimate(spec, profile, mode="eval", registry=registry)
    assert estimate is None
    assert any("lacks estimator hints" in e and "nodes.attn_0" in e for e in errors)


def test_modular_model_rejects_state_in_non_decode_mode() -> None:
    registry = _fresh_registry()
    profile = load_profile(PROFILE_8GB)
    spec = _make_tiny_spec(precision="fp32", placement="cpu", tied=True)
    model = build_model(spec, mode="eval", registry=registry, profile=profile)
    tokens = torch.randint(0, 64, (1, 4))

    for bad_mode in ("eval", "train"):
        with pytest.raises(ValueError, match="decode"):
            model(tokens, state=CoreState(), ctx=ExecContext(mode=bad_mode, seq_len=4))


def test_micro_bridge_param_count_matches_microlm_and_uses_package_profile() -> None:
    from importlib.resources import as_file

    from farabi.micro.blocks import MicroLM, build_baseline_graph_spec, count_params
    from farabi.micro.train import DEFAULT_PROFILE_RESOURCE

    with as_file(DEFAULT_PROFILE_RESOURCE) as path:
        profile = load_profile(path)
    assert profile.id == "8gb-laptop"

    lm_1 = MicroLM(256, 64, 2, 4, "baseline", loops=1)
    lm_2 = MicroLM(256, 64, 2, 4, "baseline", loops=2)
    spec = build_baseline_graph_spec(
        vocab=256, d_model=64, n_layers=2, n_heads=4, precision="fp32", placement="cpu"
    )
    model = build_model(spec, mode="eval", registry=_fresh_registry(), profile=profile)
    assert model.count_params()["distinct"] == count_params(lm_1) == count_params(lm_2)


def test_custom_cuda_plugin_fixed_state_estimator_is_context_independent() -> None:
    from farabi.core.graph import validate_graph_with_estimate
    from farabi.core.registry import NodeMemoryHint

    class _RecurrentMixer(torch.nn.Module):
        def __init__(self, d_model: int = 32) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(d_model, d_model)

        def forward(self, x: torch.Tensor, state: object, ctx: ExecContext):
            return self.proj(x), state

    def _estimate(cfg: dict, precision: str) -> NodeMemoryHint:
        del cfg, precision
        return NodeMemoryHint(param_count=1024, fixed_state_bytes=1024 * 1024)

    registry = _fresh_registry()
    registry.register(
        PluginMeta(
            name="recurrent_fixed",
            kind="mixer",
            version="0.1.0",
            state_scaling="O(1)",
            supported_precisions=("bf16", "fp32"),
        ),
        _RecurrentMixer,
        estimator=_estimate,
    )

    spec = _make_tiny_spec(precision="bf16", placement="cuda:0", tied=True)
    spec.nodes["attn_0"] = NodeSpec(
        plugin="recurrent_fixed",
        kind="mixer",
        config={"d_model": 64},
        precision="bf16",
        placement="cuda:0",
    )
    # Remove the KV-cache attention layer so total state comes solely from recurrent_fixed.
    del spec.nodes["attn_1"]
    spec.depth_schedule["steps"] = ["attn_0", "mlp_0", "mlp_1"]

    profile_8k = HardwareProfile(
        id="p-8k",
        vram_total_mib=8192,
        torch_usable_mib=8000,
        idle_context_mib=550,
        vram_budget_mib=7500,
        ram_gb=16.0,
        target_context=8192,
        allow_cpu_offload=True,
    )
    profile_16k = HardwareProfile(
        id="p-16k",
        vram_total_mib=8192,
        torch_usable_mib=8000,
        idle_context_mib=550,
        vram_budget_mib=7500,
        ram_gb=16.0,
        target_context=16384,
        allow_cpu_offload=True,
    )
    spec.encoder.config["max_seq_len"] = 16384

    errs_8k, est_8k = validate_graph_with_estimate(spec, profile_8k, registry=registry)
    errs_16k, est_16k = validate_graph_with_estimate(spec, profile_16k, registry=registry)
    assert errs_8k == []
    assert errs_16k == []
    assert est_8k is not None and est_16k is not None
    assert est_8k.state_mib == pytest.approx(1.0)
    assert est_16k.state_mib == pytest.approx(1.0)


def test_modular_model_collects_and_clears_aux_losses() -> None:
    torch.manual_seed(0)
    registry = _fresh_registry()
    profile = load_profile(PROFILE_8GB)
    spec = _make_tiny_spec(precision="fp32", placement="cpu", tied=True)
    model = build_model(spec, mode="train", registry=registry, profile=profile)
    tokens = torch.randint(0, 64, (2, 4))

    out, _ = model(tokens, state=None, ctx=ExecContext("train", seq_len=4))
    assert "logits" in out
    assert model.last_aux_losses == {}

    class _AuxMixin(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module, emit: bool = True) -> None:
            super().__init__()
            self.inner = inner
            self.emit = emit
            self.last_aux_loss: torch.Tensor | None = None

        def forward(self, x: torch.Tensor, state: object, ctx: ExecContext):
            y, s = self.inner(x, state, ctx)
            if self.emit:
                self.last_aux_loss = y.float().pow(2).mean()
            return y, s

    wrapped = _AuxMixin(model.nodes["mlp_0"])
    model.nodes["mlp_0"] = wrapped
    model(tokens, state=None, ctx=ExecContext("train", seq_len=4))
    assert "nodes.mlp_0" in model.last_aux_losses
    assert model.last_aux_losses["nodes.mlp_0"].requires_grad
    assert wrapped.last_aux_loss is None

    # On the next forward when nothing emits aux_loss, last_aux_losses resets to empty.
    wrapped.emit = False
    model(tokens, state=None, ctx=ExecContext("train", seq_len=4))
    assert model.last_aux_losses == {}

    # Also collects from active_state.aux_losses in decode mode.
    state = CoreState(aux_losses={"mem_aux": torch.tensor(0.5)})
    model(tokens[:, :1], state=state, ctx=ExecContext("decode", seq_len=1))
    assert "mem_aux" in model.last_aux_losses
    assert model.last_aux_losses["mem_aux"].item() == pytest.approx(0.5)


def test_graph_spec_roundtrips_source_weights(tmp_path: Path) -> None:
    sw = {
        "format": "safetensors",
        "path": "model.safetensors",
        "adapter": "llama_like",
        "donor_id": "Qwen/Qwen2.5-0.5B-Instruct",
    }
    spec_none = _make_tiny_spec()
    assert spec_none.source_weights is None
    assert "source_weights" not in spec_none.to_dict()

    spec_with = _make_tiny_spec()
    spec_with.source_weights = sw
    as_dict = spec_with.to_dict()
    assert as_dict["source_weights"] == sw
    as_dict["source_weights"]["donor_id"] = "mutated"
    assert spec_with.source_weights["donor_id"] == "Qwen/Qwen2.5-0.5B-Instruct"

    out_path = tmp_path / "with_sw.yaml"
    save_graph_spec(spec_with, out_path)
    reloaded = load_graph_spec(out_path)
    assert reloaded.source_weights == sw

    # Reject non-mapping source_weights (e.g., list or string).
    for bad_sw in (["model.safetensors"], "model.safetensors", 42):
        raw = spec_none.to_dict()
        raw["source_weights"] = bad_sw
        bad_path = tmp_path / "bad_sw.yaml"
        bad_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        with pytest.raises(ValueError, match="source_weights"):
            load_graph_spec(bad_path)
