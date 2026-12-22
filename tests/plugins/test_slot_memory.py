"""Tests for dual-mode external working memory plugin: slot_working_memory."""

from __future__ import annotations

import pytest
import torch

from farabi.core.contracts import ExecContext
from farabi.core.graph import (
    GraphSpec,
    NodeSpec,
    build_model,
    validate_graph_with_estimate,
)
from farabi.core.registry import PluginRegistry
from farabi.core.state import CoreState
from farabi.plugins import register_builtin_plugins
from farabi.plugins.memory.slot_memory import SlotWorkingMemory
from farabi.profiles import HardwareProfile
from farabi.profiles.estimate import MIB


def _make_profile(target_context: int, *, allow_cpu_offload: bool = False) -> HardwareProfile:
    return HardwareProfile(
        id=f"test-{target_context}",
        vram_total_mib=8192,
        torch_usable_mib=7680,
        idle_context_mib=256,
        vram_budget_mib=7168,
        ram_gb=32.0,
        target_context=target_context,
        allow_cpu_offload=allow_cpu_offload,
    )


def _make_memory_graph(
    memory_cfg: dict,
    *,
    precision: str = "fp32",
    placement: str = "cpu",
    max_seq_len: int = 32768,
) -> GraphSpec:
    return GraphSpec(
        schema_version=1,
        id="test-slot-working-memory",
        description="test graph with external slot working memory",
        license="MIT",
        origin="scratch",
        target_profile="test-profile",
        encoder=NodeSpec(
            plugin="byte",
            kind="encoder",
            config={"vocab_size": 256, "d_model": 32, "max_seq_len": max_seq_len},
            precision=precision,  # type: ignore[arg-type]
            placement=placement,
        ),
        nodes={
            "attn_0": NodeSpec(
                plugin="softmax_attn",
                kind="mixer",
                config={"d_model": 32, "n_heads": 4, "bias": False},
                precision=precision,  # type: ignore[arg-type]
                placement=placement,
            ),
            "mlp_0": NodeSpec(
                plugin="mlp",
                kind="channel",
                config={"d_model": 32, "expansion": 2, "activation": "gelu"},
                precision=precision,  # type: ignore[arg-type]
                placement=placement,
            ),
        },
        depth_schedule={
            "plugin": "sequential",
            "kind": "depth",
            "steps": ["attn_0", "mlp_0"],
        },
        memory=NodeSpec(
            plugin="slot_working_memory",
            kind="memory",
            config=memory_cfg,
            precision=precision,  # type: ignore[arg-type]
            placement=placement,
        ),
        readouts={
            "lm": NodeSpec(
                plugin="lm_head",
                kind="readout",
                config={"d_model": 32, "vocab_size": 256},
                precision=precision,  # type: ignore[arg-type]
                placement=placement,
            )
        },
    )


def test_slot_memory_full_vs_incremental_parity() -> None:
    torch.manual_seed(0)
    mem_mod = SlotWorkingMemory(d_model=32, n_slots=8, n_heads=4, bias=False)
    mem_mod.eval()

    x = torch.randn(2, 10, 32)
    full_out, full_state = mem_mod(x, None, ExecContext(mode="eval", seq_len=10, causal=True))
    assert full_state is None
    assert full_out.shape == (2, 10, 32)

    out_prefill, mem = mem_mod(x[:, :4], None, ExecContext(mode="decode", seq_len=4, causal=True))
    assert mem is not None
    assert mem.shape == (2, 8, 32)

    out_chunk, mem = mem_mod(x[:, 4:7], mem, ExecContext(mode="decode", seq_len=3, causal=True))
    assert mem is not None
    assert mem.shape == (2, 8, 32)

    outputs = [out_prefill, out_chunk]
    step_ctx = ExecContext(mode="decode", seq_len=1, causal=True)
    for t in range(7, 10):
        out_t, mem = mem_mod(x[:, t : t + 1], mem, step_ctx)
        assert mem is not None
        assert mem.shape == (2, 8, 32)
        outputs.append(out_t)

    inc_out = torch.cat(outputs, dim=1)
    assert torch.allclose(full_out, inc_out, atol=1e-5, rtol=1e-5)

    # Full-sequence decode returns the exact same final memory state as incremental decode.
    full_dec_out, full_dec_mem = mem_mod(
        x, None, ExecContext(mode="decode", seq_len=10, causal=True)
    )
    assert full_dec_mem is not None
    assert torch.allclose(full_dec_out, full_out, atol=1e-5, rtol=1e-5)
    assert torch.allclose(full_dec_mem, mem, atol=1e-5, rtol=1e-5)


def test_slot_memory_state_is_constant_o1_and_differentiable() -> None:
    torch.manual_seed(1)
    mem_mod = SlotWorkingMemory(d_model=32, n_slots=8, n_heads=4, bias=False)

    # State shape stays O(1) across varying sequence lengths.
    for seq_len in (1, 5, 19, 37):
        x_len = torch.randn(2, seq_len, 32)
        _, mem = mem_mod(x_len, None, ExecContext(mode="decode", seq_len=seq_len, causal=True))
        assert mem is not None
        assert mem.shape == (2, 8, 32)

    # Loss backward produces finite non-zero gradients on read, write, and init_slots.
    mem_mod.zero_grad(set_to_none=True)
    x = torch.randn(2, 10, 32, requires_grad=True)
    out, state = mem_mod(x, None, ExecContext(mode="train", seq_len=10, causal=True))
    assert state is None
    out.pow(2).mean().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad.abs().sum().item() > 0.0
    for name, param in mem_mod.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"

    assert mem_mod.init_slots.grad is not None
    assert mem_mod.init_slots.grad.abs().sum().item() > 0.0


def test_slot_memory_estimator_fixed_o1_and_exact_params() -> None:
    local = PluginRegistry()
    register_builtin_plugins(local)
    register_builtin_plugins(local)  # idempotent

    meta, _ = local.get("memory", "slot_working_memory")
    assert meta.state_scaling == "O(1)"
    assert meta.kernel_reqs == ()

    cfg = {"d_model": 32, "n_slots": 8, "n_heads": 4, "bias": False}
    mod = SlotWorkingMemory(**cfg)
    actual_params = sum(p.numel() for p in mod.parameters())
    est = local.get_estimator("memory", "slot_working_memory")
    assert est is not None

    hint_bf16 = est(cfg, "bf16")
    hint_fp32 = est(cfg, "fp32")
    assert hint_bf16.param_count == float(actual_params)
    assert hint_fp32.param_count == float(actual_params)
    assert hint_bf16.state_bytes_per_token == 0.0
    assert hint_fp32.state_bytes_per_token == 0.0
    assert hint_bf16.fixed_state_bytes == float(8 * 32 * 2)
    assert hint_fp32.fixed_state_bytes == float(8 * 32 * 4)

    # Verify bias=True matches exact parameter count too.
    cfg_bias = {"d_model": 32, "n_slots": 8, "n_heads": 4, "bias": True}
    actual_bias_params = sum(p.numel() for p in SlotWorkingMemory(**cfg_bias).parameters())
    assert est(cfg_bias, "bf16").param_count == float(actual_bias_params)

    # state_mib is identical at target_context=8192 and 32768 for O(1) graph.
    def _make_o1_graph() -> GraphSpec:
        g = _make_memory_graph(cfg, precision="bf16", placement="cuda:0", max_seq_len=32768)
        g.nodes = {
            "mix_0": NodeSpec(
                plugin="gated_deltanet",
                kind="mixer",
                config={"d_model": 32, "n_heads": 4, "bias": False},
                precision="bf16",
                placement="cuda:0",
            )
        }
        g.depth_schedule = {"plugin": "sequential", "kind": "depth", "steps": ["mix_0"]}
        return g

    graph_o1 = _make_o1_graph()
    err_8k, est_8k = validate_graph_with_estimate(
        graph_o1, _make_profile(8192), mode="decode", registry=local
    )
    err_32k, est_32k = validate_graph_with_estimate(
        graph_o1, _make_profile(32768), mode="decode", registry=local
    )
    assert err_8k == [] and err_32k == []
    assert est_8k is not None and est_32k is not None
    assert est_8k.state_mib == est_32k.state_mib
    expected_mem_bytes = float(8 * 32 * 2)
    expected_gd_bytes = float(4 * 8 * 8 * 4)
    assert est_8k.state_mib == pytest.approx((expected_mem_bytes + expected_gd_bytes) / MIB)

    # CoreState compatibility.
    x = torch.randn(3, 10, 32)
    _, mem_state = mod(x, None, ExecContext(mode="decode", seq_len=10, causal=True))
    cs = CoreState()
    cs.set_node_state("memory", mem_state)
    assert cs.memory_bytes() == 3 * 8 * 32 * 4
    assert cs.slice_batch(slice(0, 2)).node_state("memory").shape == (2, 8, 32)
    assert cs.detach().node_state("memory").requires_grad is False


def test_slot_memory_integrates_into_modular_model() -> None:
    torch.manual_seed(2)
    local = PluginRegistry()
    register_builtin_plugins(local)

    spec = _make_memory_graph(
        {"d_model": 32, "n_slots": 8, "n_heads": 4, "bias": False},
        precision="fp32",
        placement="cpu",
        max_seq_len=8192,
    )
    profile = _make_profile(8192, allow_cpu_offload=True)
    errors, estimate = validate_graph_with_estimate(
        spec, profile, mode="decode", registry=local
    )
    assert errors == []
    assert estimate is not None

    model = build_model(spec, mode="eval", registry=local, profile=profile)
    model.eval()
    assert isinstance(model.memory, SlotWorkingMemory)

    tokens = torch.randint(0, 256, (2, 10))
    full_out, full_state = model(tokens, None, ExecContext(mode="eval", seq_len=10, causal=True))
    assert full_state is None
    assert full_out["logits"].shape == (2, 10, 256)

    # Prefill(4) + chunk(3) + 3 single-token decode steps.
    prefill_out, state = model(
        tokens[:, :4], None, ExecContext(mode="decode", seq_len=4, causal=True)
    )
    assert state is not None
    assert state.node_state("memory").shape == (2, 8, 32)

    chunk_out, state = model(
        tokens[:, 4:7], state, ExecContext(mode="decode", seq_len=3, causal=True)
    )
    assert state is not None
    assert state.node_state("memory").shape == (2, 8, 32)

    logits_parts = [prefill_out["logits"], chunk_out["logits"]]
    step_ctx = ExecContext(mode="decode", seq_len=1, causal=True)
    for t in range(7, 10):
        step_out, state = model(tokens[:, t : t + 1], state, step_ctx)
        assert state is not None
        assert state.node_state("memory").shape == (2, 8, 32)
        logits_parts.append(step_out["logits"])

    inc_logits = torch.cat(logits_parts, dim=1)
    assert torch.allclose(full_out["logits"], inc_logits, atol=1e-5, rtol=1e-5)


def test_slot_memory_edge_cases_and_validation() -> None:
    torch.manual_seed(3)
    mem_mod = SlotWorkingMemory(d_model=32, n_slots=8, n_heads=4, bias=False)
    mem_mod.eval()

    x_empty = torch.randn(2, 0, 32)
    out_eval, st_eval = mem_mod(x_empty, None, ExecContext(mode="eval", seq_len=0, causal=True))
    assert out_eval.shape == (2, 0, 32)
    assert st_eval is None

    init_mem = torch.randn(2, 8, 32)
    out_dec, st_dec = mem_mod(x_empty, init_mem, ExecContext(mode="decode", seq_len=0, causal=True))
    assert out_dec.shape == (2, 0, 32)
    assert st_dec is not None and torch.equal(st_dec, init_mem)

    x = torch.randn(2, 4, 32)
    with pytest.raises(ValueError, match="causal"):
        mem_mod(x, None, ExecContext(mode="eval", seq_len=4, causal=False))
    with pytest.raises(ValueError, match="state shape"):
        mem_mod(x, torch.zeros(2, 4, 32), ExecContext(mode="decode", seq_len=4, causal=True))
    with pytest.raises(ValueError, match="divisible"):
        SlotWorkingMemory(d_model=30, n_slots=8, n_heads=4)
