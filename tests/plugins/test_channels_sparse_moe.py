"""Tests for sparse_topk and moe_routed dual-mode channel mixer plugins."""

from __future__ import annotations

import math

import pytest
import torch

from farabi.core.contracts import ExecContext
from farabi.core.graph import GraphSpec, NodeSpec, build_model
from farabi.core.registry import PluginRegistry
from farabi.plugins import register_builtin_plugins
from farabi.plugins.channels.moe_routed import MoERoutedMLP
from farabi.plugins.channels.sparse_topk import SparseTopKMLP


def _make_moe_graph(
    *,
    d_model: int = 32,
    n_experts: int = 4,
    top_k: int = 2,
    expert_expansion: int = 2,
    activation: str = "swiglu",
    precision: str = "fp32",
    placement: str = "cpu",
) -> GraphSpec:
    return GraphSpec(
        schema_version=1,
        id="test-moe-graph",
        description="test graph with moe_routed",
        license="MIT",
        origin="scratch",
        target_profile="test-cpu",
        encoder=NodeSpec(
            plugin="byte",
            kind="encoder",
            config={"vocab_size": 256, "d_model": d_model, "max_seq_len": 64},
            precision=precision,  # type: ignore[arg-type]
            placement=placement,
        ),
        nodes={
            "moe_0": NodeSpec(
                plugin="moe_routed",
                kind="channel",
                config={
                    "d_model": d_model,
                    "n_experts": n_experts,
                    "top_k": top_k,
                    "expert_expansion": expert_expansion,
                    "activation": activation,
                },
                precision=precision,  # type: ignore[arg-type]
                placement=placement,
            )
        },
        depth_schedule={"plugin": "sequential", "kind": "depth", "steps": ["moe_0"]},
        memory=None,
        readouts={
            "lm": NodeSpec(
                plugin="lm_head",
                kind="readout",
                config={"d_model": d_model, "vocab_size": 256},
                precision=precision,  # type: ignore[arg-type]
                placement=placement,
            )
        },
    )


def test_sparse_topk_enforces_active_fraction_and_backward() -> None:
    torch.manual_seed(0)
    mlp = SparseTopKMLP(d_model=32, expansion=4, active_fraction=0.25)
    x = torch.randn(2, 8, 32, requires_grad=True)
    ctx = ExecContext(mode="train", seq_len=8)

    captured_sparse: list[torch.Tensor] = []

    def _hook(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        captured_sparse.append(inp[0].detach())

    handle = mlp.fc2.register_forward_pre_hook(_hook)
    try:
        out, state = mlp(x, None, ctx)
    finally:
        handle.remove()

    assert state is None
    assert out.shape == (2, 8, 32)
    assert len(captured_sparse) == 1
    sparse_act = captured_sparse[0]
    active_per_token = (sparse_act != 0).sum(dim=-1)
    hidden = 32 * 4
    expected_k = max(1, int(round(hidden * 0.25)))
    assert (active_per_token <= expected_k).all()
    actual_active_frac = float((sparse_act != 0).float().mean().item())
    assert actual_active_frac <= 0.25 + 1e-9
    assert 0.0 <= mlp.last_sparsity <= 1.0
    assert math.isclose(mlp.last_sparsity, 1.0 - actual_active_frac, abs_tol=1e-6)

    loss = out.sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and (x.grad.abs() > 0).any()
    for name, param in mlp.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert (param.grad.abs() > 0).any(), f"Zero grad for {name}"


@pytest.mark.parametrize("bad_frac", [0.0, -0.1, 1.1, float("nan"), float("inf"), True, False])
def test_sparse_topk_validates_active_fraction(bad_frac: float | bool) -> None:
    with pytest.raises(ValueError):
        SparseTopKMLP(d_model=32, expansion=4, active_fraction=bad_frac)  # type: ignore[arg-type]


def test_moe_routed_shapes_aux_loss_and_backward() -> None:
    torch.manual_seed(1)
    moe = MoERoutedMLP(
        d_model=32,
        n_experts=4,
        top_k=2,
        expert_expansion=2,
        activation="swiglu",
    )
    x = torch.randn(2, 8, 32, requires_grad=True)
    ctx = ExecContext(mode="train", seq_len=8)

    out, state = moe(x, None, ctx)
    assert state is None
    assert out.shape == (2, 8, 32)
    assert moe.last_aux_loss is not None
    assert moe.last_aux_loss.ndim == 0
    assert torch.isfinite(moe.last_aux_loss)
    assert moe.last_aux_loss.item() >= 0.0

    # Verify gradients flow through BOTH router and selected experts from output alone.
    loss = out.sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and (x.grad.abs() > 0).any()
    assert moe.router.weight.grad is not None
    assert torch.isfinite(moe.router.weight.grad).all()
    assert (moe.router.weight.grad.abs() > 0).any()

    selected_with_grad = 0
    for expert in moe.experts:
        if any(p.grad is not None and (p.grad.abs() > 0).any() for p in expert.parameters()):
            selected_with_grad += 1
            for p in expert.parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all()
    assert selected_with_grad >= 1

    # Edge case: single token routed to 1 of 4 experts (3 experts receive 0 tokens).
    moe.zero_grad(set_to_none=True)
    x_one = torch.randn(1, 1, 32, requires_grad=True)
    moe_top1 = MoERoutedMLP(
        d_model=32,
        n_experts=4,
        top_k=1,
        expert_expansion=2,
        activation="gelu",
    )
    out_one, state_one = moe_top1(x_one, None, ExecContext(mode="train", seq_len=1))
    assert state_one is None
    assert out_one.shape == (1, 1, 32)
    assert moe_top1.last_aux_loss is not None
    assert torch.isfinite(moe_top1.last_aux_loss)
    assert moe_top1.last_aux_loss.item() >= 0.0

    (out_one.sum() + moe_top1.last_aux_loss).backward()
    assert x_one.grad is not None and torch.isfinite(x_one.grad).all()
    assert moe_top1.router.weight.grad is not None
    assert torch.isfinite(moe_top1.router.weight.grad).all()
    active_experts = sum(
        1
        for expert in moe_top1.experts
        if any(p.grad is not None and (p.grad.abs() > 0).any() for p in expert.parameters())
    )
    assert active_experts == 1


def test_moe_routed_matches_manual_reference() -> None:
    torch.manual_seed(42)
    moe = MoERoutedMLP(
        d_model=16,
        n_experts=4,
        top_k=2,
        expert_expansion=2,
        activation="swiglu",
    )
    moe.eval()
    x = torch.randn(2, 5, 16)
    out, state = moe(x, None, ExecContext(mode="eval", seq_len=5))
    assert state is None

    h = moe.norm(x)
    h_flat = h.reshape(-1, 16)
    logits = moe.router(h_flat).float()
    probs = torch.softmax(logits, dim=-1)
    topk_vals, topk_idx = torch.topk(logits, k=2, dim=-1)
    topk_w = torch.softmax(topk_vals, dim=-1)

    expected = torch.zeros_like(h_flat)
    for t in range(h_flat.size(0)):
        for k_i in range(2):
            e_idx = int(topk_idx[t, k_i].item())
            expected[t] += topk_w[t, k_i] * moe.experts[e_idx](h_flat[t : t + 1]).squeeze(0)
    expected = x + expected.reshape_as(x)
    assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)

    importance = probs.mean(dim=0)
    counts = torch.zeros(4)
    for t in range(h_flat.size(0)):
        for k_i in range(2):
            counts[int(topk_idx[t, k_i].item())] += 1.0
    load = counts / (h_flat.size(0) * 2)
    expected_aux = 4.0 * torch.sum(importance * load)
    assert moe.last_aux_loss is not None
    assert torch.allclose(moe.last_aux_loss, expected_aux, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("activation", ["gelu", "swiglu"])
def test_moe_estimator_counts_all_experts_not_only_topk(activation: str) -> None:
    reg = PluginRegistry()
    register_builtin_plugins(reg)

    cfg = {
        "d_model": 32,
        "n_experts": 4,
        "top_k": 1,
        "expert_expansion": 2,
        "activation": activation,
    }
    _, factory = reg.get("channel", "moe_routed")
    est = reg.get_estimator("channel", "moe_routed")
    assert est is not None

    moe = factory(**cfg)
    hint = est(cfg, "bf16")
    actual_params = sum(p.numel() for p in moe.parameters())
    assert hint.param_count == float(actual_params)
    assert hint.state_bytes_per_token == 0.0
    assert hint.fixed_state_bytes == 0.0

    # Also verify sparse_topk estimator matches actual parameter count exactly.
    sparse_cfg = {"d_model": 32, "expansion": 4, "active_fraction": 0.25}
    _, sparse_factory = reg.get("channel", "sparse_topk")
    sparse_est = reg.get_estimator("channel", "sparse_topk")
    assert sparse_est is not None
    sparse_mod = sparse_factory(**sparse_cfg)
    sparse_hint = sparse_est(sparse_cfg, "bf16")
    assert sparse_hint.param_count == float(sum(p.numel() for p in sparse_mod.parameters()))
    assert sparse_hint.state_bytes_per_token == 0.0
    assert sparse_hint.fixed_state_bytes == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_experts": 4, "top_k": 5},
        {"n_experts": 4, "top_k": 0},
        {"n_experts": 4, "top_k": -1},
        {"n_experts": 0, "top_k": 0},
        {"n_experts": -2, "top_k": 1},
        {"n_experts": 4, "top_k": 2, "activation": "relu"},
        {"n_experts": 4, "top_k": 2, "expert_expansion": 0},
        {"n_experts": True, "top_k": 1},
    ],
)
def test_moe_validates_top_k_bounds(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        MoERoutedMLP(d_model=32, **kwargs)


def test_moe_integrates_with_modular_model_last_aux_losses() -> None:
    torch.manual_seed(3)
    reg = PluginRegistry()
    register_builtin_plugins(reg)

    spec = _make_moe_graph(d_model=32, n_experts=4, top_k=2, expert_expansion=2)
    model = build_model(spec, mode="train", registry=reg)
    tokens = torch.randint(0, 256, (2, 10))
    out, state = model(tokens, state=None, ctx=ExecContext(mode="train", seq_len=10))
    assert state is None
    assert out["logits"].shape == (2, 10, 256)
    assert "nodes.moe_0" in model.last_aux_losses
    aux = model.last_aux_losses["nodes.moe_0"]
    assert aux.ndim == 0
    assert torch.isfinite(aux)
    assert aux.item() >= 0.0
    # Node attribute is cleared by ModularModel after collection.
    assert model.nodes["moe_0"].last_aux_loss is None

    total_loss = out["logits"].mean() + 0.01 * aux
    total_loss.backward()
    assert model.nodes["moe_0"].router.weight.grad is not None
    assert torch.isfinite(model.nodes["moe_0"].router.weight.grad).all()


def test_moe_routed_supports_bf16_autocast() -> None:
    torch.manual_seed(9)
    moe = MoERoutedMLP(d_model=32, n_experts=4, top_k=2, expert_expansion=2)
    x = torch.randn(2, 6, 32, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, state = moe(x, None, ExecContext(mode="train", seq_len=6))
    assert state is None
    assert out.shape == (2, 6, 32)
    assert moe.last_aux_loss is not None
    assert moe.last_aux_loss.dtype == torch.float32
    assert torch.isfinite(moe.last_aux_loss)
    (out.float().sum() + moe.last_aux_loss).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert moe.router.weight.grad is not None and torch.isfinite(moe.router.weight.grad).all()

