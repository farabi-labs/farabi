"""Tests for offline activation-cached block-local node distillation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from farabi.core.contracts import ExecContext
from farabi.core.graph import GraphSpec, NodeSpec, build_model
from farabi.plugins import GatedDeltaNetMixer, register_builtin_plugins
from farabi.profiles import HardwareProfile
from farabi.train import (
    DistillConfig,
    DistillResult,
    cache_node_activations,
    distill_node_local,
)

_CPU_PROFILE = HardwareProfile(
    id="tiny-cpu",
    vram_total_mib=8192,
    torch_usable_mib=7500,
    idle_context_mib=0,
    vram_budget_mib=7500,
    ram_gb=16.0,
    target_context=64,
    allow_cpu_offload=True,
    num_gpus=1,
    measured=False,
)


def _make_tiny_donor_model() -> object:
    register_builtin_plugins()
    torch.manual_seed(13)
    spec = GraphSpec(
        schema_version=1,
        id="tiny-donor-2l",
        description="Tiny 2-layer donor model for distillation tests",
        license="apache-2.0",
        origin="transplant",
        target_profile=_CPU_PROFILE.id,
        encoder=NodeSpec(
            plugin="token_embed",
            kind="encoder",
            config={"vocab_size": 128, "d_model": 64},
            precision="fp32",
            placement="cpu",
        ),
        nodes={
            "attn_0": NodeSpec(
                plugin="rope_attn",
                kind="mixer",
                config={
                    "d_model": 64,
                    "n_heads": 4,
                    "n_kv_heads": 2,
                    "qkv_bias": True,
                    "o_bias": False,
                    "rope_theta": 1e6,
                    "rms_norm_eps": 1e-6,
                },
                precision="fp32",
                placement="cpu",
            ),
            "mlp_0": NodeSpec(
                plugin="rms_swiglu",
                kind="channel",
                config={"d_model": 64, "intermediate_size": 128, "rms_norm_eps": 1e-6},
                precision="fp32",
                placement="cpu",
            ),
            "attn_1": NodeSpec(
                plugin="rope_attn",
                kind="mixer",
                config={
                    "d_model": 64,
                    "n_heads": 4,
                    "n_kv_heads": 2,
                    "qkv_bias": True,
                    "o_bias": False,
                    "rope_theta": 1e6,
                    "rms_norm_eps": 1e-6,
                },
                precision="fp32",
                placement="cpu",
            ),
            "mlp_1": NodeSpec(
                plugin="rms_swiglu",
                kind="channel",
                config={"d_model": 64, "intermediate_size": 128, "rms_norm_eps": 1e-6},
                precision="fp32",
                placement="cpu",
            ),
        },
        depth_schedule={
            "plugin": "sequential",
            "steps": ["attn_0", "mlp_0", "attn_1", "mlp_1"],
        },
        memory=None,
        readouts={
            "lm_head": NodeSpec(
                plugin="rms_lm_head",
                kind="readout",
                config={
                    "d_model": 64,
                    "vocab_size": 128,
                    "rms_norm_eps": 1e-6,
                    "tied_from": "encoder.embed.weight",
                },
                precision="fp32",
                placement="cpu",
            )
        },
    )
    return build_model(spec, mode="eval", profile=_CPU_PROFILE)


def _read_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_cache_and_distill_rope_attn_to_gated_deltanet_cpu(tmp_path: Path) -> None:
    donor = _make_tiny_donor_model()
    gen = torch.Generator().manual_seed(42)
    # Disjoint sequences drawn from the full vocabulary distribution [0, 128).
    all_rows = torch.randint(0, 128, (24, 16), generator=gen)
    train_batches = [
        all_rows[:8],
        all_rows[8:16],
    ]
    val_batches = [
        all_rows[16:24],
    ]

    cache_dir = tmp_path / "cache"
    returned_dir = cache_node_activations(
        donor,
        "attn_1",
        train_batches,
        val_batches,
        out_dir=cache_dir,
        cache_dtype="fp32",
    )
    assert returned_dir == cache_dir
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["node_id"] == "attn_1"
    assert meta["cache_dtype"] == "fp32"
    assert meta["d_model"] == 64
    assert meta["train_count"] == 16
    assert meta["val_count"] == 8
    assert meta["overlap"] == 0
    assert meta["input_shape"] == [8, 16, 64]
    assert meta["target_shape"] == [8, 16, 64]

    # Unload donor before distillation.
    del donor

    # Measure step-0 val_mse for identical seed initialization.
    val_data = torch.load(cache_dir / "val.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(0)
    init_student = GatedDeltaNetMixer(d_model=64, n_heads=4).to(dtype=torch.float32).eval()
    with torch.no_grad():
        x_val = val_data["inputs"][0].float()
        y_val = val_data["targets"][0].float()
        pred_0, _ = init_student(x_val, None, ExecContext(mode="eval", seq_len=x_val.size(1)))
        init_val_mse = float(F.mse_loss(pred_0, y_val).item())

    events_path = tmp_path / "events.jsonl"
    out_weights = tmp_path / "out" / "attn_1_deltanet.safetensors"
    cfg = DistillConfig(
        node_id="attn_1",
        replacement_plugin="gated_deltanet",
        replacement_kind="mixer",
        replacement_config={"d_model": 64, "n_heads": 4},
        max_steps=20,
        batch_size=8,
        lr=3e-3,
        cosine_weight=0.1,
        seed=0,
        device="cpu",
    )
    result = distill_node_local(
        cache_dir,
        cfg,
        out_weights_path=out_weights,
        profile=_CPU_PROFILE,
        events_path=events_path,
    )

    assert isinstance(result, DistillResult)
    assert result.node_id == "attn_1"
    assert result.replacement_plugin == "gated_deltanet"
    assert result.steps == 20
    assert result.val_mse < init_val_mse
    assert -1.0 <= result.val_cosine <= 1.0
    assert result.peak_vram_mib == 0.0
    assert result.idle_context_mib == 0.0
    assert result.total_estimated_mib == 0.0
    assert result.weights_path == out_weights
    assert isinstance(result.kernel_backends, dict)
    assert out_weights.is_file()

    saved_sd = load_file(str(out_weights), device="cpu")
    assert set(saved_sd.keys()) == set(init_student.state_dict().keys())
    for tensor in saved_sd.values():
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()

    events = _read_events(events_path)
    event_types = [ev["type"] for ev in events]
    assert event_types[0] == "run_started"
    assert "preflight_result" in event_types
    assert "step_metrics" in event_types
    assert event_types[-1] == "run_finished"
    step_events = [ev for ev in events if ev["type"] == "step_metrics"]
    assert len(step_events) == 20


def test_cache_node_activations_rejects_overlap_and_unknown_node(tmp_path: Path) -> None:
    donor = _make_tiny_donor_model()
    shared_row = torch.arange(16, dtype=torch.long).unsqueeze(0)
    train_batches = [torch.cat([shared_row, torch.arange(16, 32).unsqueeze(0)], dim=0)]
    val_batches = [shared_row.clone()]

    with pytest.raises(ValueError, match="overlap"):
        cache_node_activations(
            donor,
            "attn_1",
            train_batches,
            val_batches,
            out_dir=tmp_path / "overlap_cache",
        )

    # Different integer dtypes with identical token IDs must still be caught as overlap.
    with pytest.raises(ValueError, match="overlap"):
        cache_node_activations(
            donor,
            "attn_1",
            train_batches,
            [shared_row.to(dtype=torch.int32)],
            out_dir=tmp_path / "overlap_dtype_cache",
        )

    with pytest.raises(ValueError, match="unknown_node"):
        cache_node_activations(
            donor,
            "unknown_node",
            train_batches,
            [torch.arange(32, 48).unsqueeze(0)],
            out_dir=tmp_path / "unknown_cache",
        )

    with pytest.raises(ValueError, match="cache_dtype"):
        cache_node_activations(
            donor,
            "attn_1",
            train_batches,
            [torch.arange(32, 48).unsqueeze(0)],
            out_dir=tmp_path / "bad_dtype",
            cache_dtype="fp8",
        )


def test_distill_node_local_rejects_nonfinite_loss_and_handles_aux_loss(tmp_path: Path) -> None:
    donor = _make_tiny_donor_model()
    gen = torch.Generator().manual_seed(99)
    train_batches = [torch.randint(0, 64, (4, 12), generator=gen)]
    val_batches = [torch.randint(64, 128, (2, 12), generator=gen)]

    # 1. MoE replacement collects last_aux_loss and records positive aux_loss in events.
    mlp_cache = tmp_path / "mlp_cache"
    cache_node_activations(
        donor,
        "mlp_1",
        train_batches,
        val_batches,
        out_dir=mlp_cache,
        cache_dtype="bf16",
    )
    del donor

    moe_events_path = tmp_path / "moe_events.jsonl"
    moe_weights = tmp_path / "mlp_1_moe.safetensors"
    moe_cfg = DistillConfig(
        node_id="mlp_1",
        replacement_plugin="moe_routed",
        replacement_kind="channel",
        replacement_config={
            "d_model": 64,
            "n_experts": 4,
            "top_k": 2,
            "expert_expansion": 2,
            "activation": "swiglu",
        },
        max_steps=5,
        batch_size=2,
        lr=1e-3,
        seed=3,
        device="cpu",
        aux_loss_weight=0.05,
    )
    moe_res = distill_node_local(
        mlp_cache,
        moe_cfg,
        out_weights_path=moe_weights,
        profile=_CPU_PROFILE,
        events_path=moe_events_path,
    )
    assert moe_res.steps == 5
    assert moe_weights.is_file()
    moe_step_events = [ev for ev in _read_events(moe_events_path) if ev["type"] == "step_metrics"]
    assert len(moe_step_events) == 5
    assert all(ev["payload"]["aux_loss"] > 0.0 for ev in moe_step_events)

    # 2. Inject NaN into cached targets -> FloatingPointError and run_failed event.
    nan_cache = tmp_path / "nan_cache"
    nan_cache.mkdir()
    train_data = torch.load(mlp_cache / "train.pt", map_location="cpu", weights_only=True)
    bad_targets = [t.clone() for t in train_data["targets"]]
    bad_targets[0][0, 0, 0] = float("nan")
    torch.save({"inputs": train_data["inputs"], "targets": bad_targets}, nan_cache / "train.pt")
    (nan_cache / "val.pt").write_bytes((mlp_cache / "val.pt").read_bytes())
    (nan_cache / "meta.json").write_bytes((mlp_cache / "meta.json").read_bytes())

    nan_events_path = tmp_path / "nan_events.jsonl"
    with pytest.raises(FloatingPointError):
        distill_node_local(
            nan_cache,
            moe_cfg,
            out_weights_path=tmp_path / "should_not_exist.safetensors",
            profile=_CPU_PROFILE,
            events_path=nan_events_path,
        )
    assert not (tmp_path / "should_not_exist.safetensors").exists()
    nan_events = _read_events(nan_events_path)
    assert nan_events[-1]["type"] == "run_failed"

    # 3. Non-int overlap metadata (bool/float/str/null) must raise ValueError.
    for bad_overlap in (False, 0.0, "0", None):
        bad_meta = json.loads((mlp_cache / "meta.json").read_text(encoding="utf-8"))
        bad_meta["overlap"] = bad_overlap
        bad_cache = tmp_path / f"bad_overlap_{type(bad_overlap).__name__}"
        bad_cache.mkdir()
        (bad_cache / "train.pt").write_bytes((mlp_cache / "train.pt").read_bytes())
        (bad_cache / "val.pt").write_bytes((mlp_cache / "val.pt").read_bytes())
        (bad_cache / "meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
        with pytest.raises(ValueError, match="overlap"):
            distill_node_local(
                bad_cache,
                moe_cfg,
                out_weights_path=tmp_path / "never.safetensors",
                profile=_CPU_PROFILE,
            )


def test_cache_node_activations_rejects_fp16_cast_overflow(tmp_path: Path) -> None:
    donor = _make_tiny_donor_model()
    # Scale the output of attn_1 so activations are finite in fp32 but overflow fp16 (> 65504).
    with torch.no_grad():
        donor.nodes["attn_1"].o_proj.weight.mul_(1e6)

    gen = torch.Generator().manual_seed(7)
    train_batches = [torch.randint(0, 64, (2, 8), generator=gen)]
    val_batches = [torch.randint(64, 128, (2, 8), generator=gen)]

    # Sanity check: the raw fp32 activations are still finite, so only the post-cast check catches it.
    with torch.no_grad():
        captured: list[torch.Tensor] = []
        handle = donor.nodes["attn_1"].register_forward_hook(
            lambda _m, _inp, out: captured.append(out[0] if isinstance(out, tuple) else out)
        )
        try:
            donor(train_batches[0], state=None, ctx=ExecContext(mode="eval", seq_len=8))
        finally:
            handle.remove()
        assert torch.isfinite(captured[0]).all()
        assert float(captured[0].abs().max().item()) > 65504.0

    with pytest.raises(FloatingPointError, match="non-finite"):
        cache_node_activations(
            donor,
            "attn_1",
            train_batches,
            val_batches,
            out_dir=tmp_path / "fp16_overflow_cache",
            cache_dtype="fp16",
        )
    assert not (tmp_path / "fp16_overflow_cache" / "train.pt").exists()


def test_distill_node_local_vram_precheck_accounts_for_adamw_overhead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from farabi.core.registry import NodeMemoryHint, REGISTRY

    donor = _make_tiny_donor_model()
    gen = torch.Generator().manual_seed(11)
    train_batches = [torch.randint(0, 64, (2, 8), generator=gen)]
    val_batches = [torch.randint(64, 128, (2, 8), generator=gen)]
    cache_dir = tmp_path / "cache"
    cache_node_activations(
        donor,
        "attn_1",
        train_batches,
        val_batches,
        out_dir=cache_dir,
        cache_dtype="fp32",
    )
    del donor

    # 2000 MiB of fp32 weights (524,288,000 params) fits under 7500 MiB at 1x,
    # but 4x (weights + grads + AdamW m/v) + idle (550 MiB) = 8550 MiB > 7500 MiB.
    params_for_2000_mib = (2000.0 * float(2**20)) / 4.0
    monkeypatch.setattr(
        REGISTRY,
        "get_estimator",
        lambda kind, name: (lambda cfg, prec: NodeMemoryHint(param_count=params_for_2000_mib)),
    )
    monkeypatch.setattr(
        "farabi.train.distill.gpu_slot",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("gpu_slot must not be acquired")),
    )

    cuda_profile = HardwareProfile(
        id="8gb-test",
        vram_total_mib=8192,
        torch_usable_mib=7500,
        idle_context_mib=550,
        vram_budget_mib=7500,
        ram_gb=16.0,
        target_context=64,
        allow_cpu_offload=True,
        num_gpus=1,
        measured=False,
    )
    cfg = DistillConfig(
        node_id="attn_1",
        replacement_plugin="gated_deltanet",
        replacement_kind="mixer",
        replacement_config={"d_model": 64, "n_heads": 4},
        max_steps=1,
        batch_size=2,
        device="cuda",
    )
    with pytest.raises(ValueError, match="4x"):
        distill_node_local(
            cache_dir,
            cfg,
            out_weights_path=tmp_path / "should_not_exist.safetensors",
            profile=cuda_profile,
        )
