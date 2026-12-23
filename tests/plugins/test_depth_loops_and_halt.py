"""Tests for damped_loop, adaptive_halt depth schedules and halt_uncertainty_head."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor, nn

from farabi.core.contracts import ExecContext
from farabi.core.graph import GraphSpec, NodeSpec, build_model
from farabi.core.registry import PluginRegistry
from farabi.core.state import CoreState
from farabi.plugins import register_builtin_plugins
from farabi.plugins.depth.adaptive_halt import AdaptiveHaltSchedule
from farabi.plugins.depth.damped_loop import DampedLoopSchedule
from farabi.plugins.readouts.halt_head import HaltUncertaintyReadout


def _make_loop_graph(
    *,
    vocab_size: int = 64,
    d_model: int = 32,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    steps: list[str] | None = None,
    schedule_plugin: str = "damped_loop",
    schedule_config: dict[str, object] | None = None,
    extra_nodes: dict[str, NodeSpec] | None = None,
    extra_readouts: dict[str, NodeSpec] | None = None,
    precision: str = "fp32",
    placement: str = "cpu",
) -> GraphSpec:
    nodes: dict[str, NodeSpec] = {
        "attn_0": NodeSpec(
            plugin="softmax_attn",
            kind="mixer",
            config={
                "d_model": d_model,
                "n_heads": n_heads,
                "n_kv_heads": n_kv_heads,
                "bias": False,
            },
            precision=precision,  # type: ignore[arg-type]
            placement=placement,
        ),
        "mlp_0": NodeSpec(
            plugin="mlp",
            kind="channel",
            config={"d_model": d_model, "expansion": 2, "activation": "gelu"},
            precision=precision,  # type: ignore[arg-type]
            placement=placement,
        ),
    }
    if extra_nodes:
        nodes.update(extra_nodes)

    readouts: dict[str, NodeSpec] = {
        "lm": NodeSpec(
            plugin="lm_head",
            kind="readout",
            config={"d_model": d_model, "vocab_size": vocab_size},
            precision=precision,  # type: ignore[arg-type]
            placement=placement,
        )
    }
    if extra_readouts:
        readouts.update(extra_readouts)

    return GraphSpec(
        schema_version=1,
        id=f"test-{schedule_plugin}",
        description=f"test graph for {schedule_plugin}",
        license="MIT",
        origin="scratch",
        target_profile="test-cpu",
        encoder=NodeSpec(
            plugin="byte",
            kind="encoder",
            config={"vocab_size": vocab_size, "d_model": d_model, "max_seq_len": 128},
            precision=precision,  # type: ignore[arg-type]
            placement=placement,
        ),
        nodes=nodes,
        depth_schedule={
            "plugin": schedule_plugin,
            "kind": "depth",
            "steps": steps if steps is not None else ["attn_0", "mlp_0"],
            "config": schedule_config if schedule_config is not None else {},
        },
        memory=None,
        readouts=readouts,
    )


def test_damped_loop_per_loop_full_vs_incremental_parity() -> None:
    register_builtin_plugins()
    torch.manual_seed(0)
    spec = _make_loop_graph(
        steps=["attn_0", "mlp_0"],
        schedule_plugin="damped_loop",
        schedule_config={"loops": 3, "damping": 0.5, "cache_policy": "per_loop"},
    )
    model = build_model(spec, mode="eval")
    model.eval()

    tokens = torch.randint(0, 64, (2, 9))

    with torch.no_grad():
        full_out, full_state = model(
            tokens, None, ExecContext(mode="eval", seq_len=tokens.size(1))
        )
        assert full_state is None
        full_logits = full_out["logits"]

        prefill_tokens = tokens[:, :4]
        prefill_out, state = model(
            prefill_tokens, None, ExecContext(mode="decode", seq_len=4)
        )
        assert state is not None
        chunks = [prefill_out["logits"]]

        for t in range(4, tokens.size(1)):
            step_tok = tokens[:, t : t + 1]
            step_out, state = model(
                step_tok, state, ExecContext(mode="decode", seq_len=1)
            )
            chunks.append(step_out["logits"])

    inc_logits = torch.cat(chunks, dim=1)
    assert torch.allclose(full_logits, inc_logits, atol=1e-5, rtol=1e-5)

    # Verify per_loop created 3 distinct KV slots with zero collision.
    expected_attn_keys = {
        "loop0:step0:attn_0",
        "loop1:step0:attn_0",
        "loop2:step0:attn_0",
    }
    assert expected_attn_keys.issubset(state.states.keys())
    for key in expected_attn_keys:
        k_cache, v_cache = state.node_state(key)
        assert k_cache.size(2) == tokens.size(1)
        assert v_cache.size(2) == tokens.size(1)


@pytest.mark.parametrize("cache_policy", ["first", "last"])
def test_damped_loop_first_and_last_cache_policies_store_one_slot_per_node(
    cache_policy: str,
) -> None:
    register_builtin_plugins()
    torch.manual_seed(1)
    spec = _make_loop_graph(
        steps=["attn_0", "mlp_0"],
        schedule_plugin="damped_loop",
        schedule_config={"loops": 3, "damping": 0.5, "cache_policy": cache_policy},
    )
    model = build_model(spec, mode="eval")
    model.eval()

    tokens = torch.randint(0, 64, (2, 9))
    with torch.no_grad():
        _, state = model(
            tokens[:, :4], None, ExecContext(mode="decode", seq_len=4)
        )
        assert state is not None
        k_prefill, v_prefill = state.node_state("attn_0")
        assert k_prefill.size(2) == 4
        assert v_prefill.size(2) == 4

        for t in range(4, tokens.size(1)):
            _, state = model(
                tokens[:, t : t + 1], state, ExecContext(mode="decode", seq_len=1)
            )
            assert state is not None

    attn_keys = [k for k in state.states if "attn_0" in k]
    assert attn_keys == ["attn_0"]
    k_final, v_final = state.node_state("attn_0")
    assert k_final.size(2) == tokens.size(1)
    assert v_final.size(2) == tokens.size(1)


@pytest.mark.parametrize("cache_policy", ["first", "last"])
def test_damped_loop_repeated_node_in_steps_has_no_key_collision(
    cache_policy: str,
) -> None:
    register_builtin_plugins()
    torch.manual_seed(2)
    spec = _make_loop_graph(
        steps=["attn_0", "mlp_0", "attn_0"],
        schedule_plugin="damped_loop",
        schedule_config={"loops": 2, "damping": 0.5, "cache_policy": cache_policy},
    )
    model = build_model(spec, mode="eval")
    model.eval()

    tokens = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        _, state = model(
            tokens[:, :3], None, ExecContext(mode="decode", seq_len=3)
        )
        assert state is not None
        for t in range(3, 6):
            _, state = model(
                tokens[:, t : t + 1], state, ExecContext(mode="decode", seq_len=1)
            )
            assert state is not None

    attn_keys = sorted(k for k in state.states if "attn_0" in k)
    assert attn_keys == ["step0:attn_0", "step2:attn_0"]
    for key in attn_keys:
        k_cache, v_cache = state.node_state(key)
        assert k_cache.size(2) == 6
        assert v_cache.size(2) == 6


def test_damped_loop_damping_formula_exact() -> None:
    class _DoubleNode(nn.Module):
        def forward(
            self, x: Tensor, state: None, ctx: ExecContext
        ) -> tuple[Tensor, None]:
            del state, ctx
            return 2.0 * x, None

    sched = DampedLoopSchedule(steps=["d"], loops=3, damping=0.25, cache_policy="per_loop")
    nodes = nn.ModuleDict({"d": _DoubleNode()})
    x0 = torch.tensor([[[1.0, 2.0]]])
    # loop 0: 2.0 * x0
    # loop 1: 2x0 + 0.25 * (4x0 - 2x0) = 2.5 * x0
    # loop 2: 2.5x0 + 0.25 * (5x0 - 2.5x0) = 3.125 * x0
    out, _ = sched.forward_nodes(nodes, x0, None, ExecContext(mode="eval", seq_len=1))
    assert torch.allclose(out, 3.125 * x0, atol=1e-6)


def test_damped_loop_accumulates_moe_aux_loss_across_loops() -> None:
    register_builtin_plugins()
    torch.manual_seed(3)
    spec = _make_loop_graph(
        steps=["moe_0"],
        schedule_plugin="damped_loop",
        schedule_config={"loops": 3, "damping": 0.5, "cache_policy": "per_loop"},
        extra_nodes={
            "moe_0": NodeSpec(
                plugin="moe_routed",
                kind="channel",
                config={
                    "d_model": 32,
                    "n_experts": 4,
                    "top_k": 2,
                    "expert_expansion": 2,
                    "activation": "swiglu",
                },
                precision="fp32",
                placement="cpu",
            )
        },
    )
    model = build_model(spec, mode="train")

    recorded_per_call: list[Tensor] = []
    orig_forward = model.nodes["moe_0"].forward

    def _spy_forward(x: Tensor, state: None, ctx: ExecContext) -> tuple[Tensor, None]:
        out, st = orig_forward(x, state, ctx)
        assert isinstance(model.nodes["moe_0"].last_aux_loss, Tensor)
        recorded_per_call.append(model.nodes["moe_0"].last_aux_loss.detach().clone())
        return out, st

    model.nodes["moe_0"].forward = _spy_forward  # type: ignore[method-assign]

    tokens = torch.randint(0, 64, (2, 5))
    out, _ = model(tokens, None, ExecContext(mode="train", seq_len=5))
    assert len(recorded_per_call) == 3
    assert "nodes.moe_0" in model.last_aux_losses
    expected_sum = sum(recorded_per_call)
    assert torch.allclose(model.last_aux_losses["nodes.moe_0"], expected_sum, atol=1e-6)

    loss = out["logits"].mean() + model.last_aux_losses["nodes.moe_0"]
    loss.backward()
    assert model.nodes["moe_0"].router.weight.grad is not None
    assert torch.isfinite(model.nodes["moe_0"].router.weight.grad).all()


def test_adaptive_halt_emits_ponder_aux_loss_and_respects_max_loops() -> None:
    register_builtin_plugins()
    torch.manual_seed(4)
    max_loops = 4
    spec = _make_loop_graph(
        steps=["attn_0", "mlp_0"],
        schedule_plugin="adaptive_halt",
        schedule_config={
            "d_model": 32,
            "max_loops": max_loops,
            "halt_threshold": 0.5,
            "ponder_weight": 0.05,
        },
    )
    model = build_model(spec, mode="train")
    sched = model.depth_schedule
    assert isinstance(sched, AdaptiveHaltSchedule)

    tokens = torch.randint(0, 64, (2, 6))
    out, state = model(tokens, None, ExecContext(mode="train", seq_len=6))
    assert state is None
    assert "depth_schedule" in model.last_aux_losses
    ponder = model.last_aux_losses["depth_schedule"]
    assert torch.isfinite(ponder).all()
    assert float(ponder.item()) > 0.0
    assert 1.0 <= sched.last_mean_loops <= float(max_loops)
    assert math.isclose(float(ponder.item()), 0.05 * sched.last_mean_loops, rel_tol=1e-5)

    loss = out["logits"].mean() + ponder
    loss.backward()
    assert sched.halt_gate.weight.grad is not None
    assert sched.halt_gate.bias.grad is not None
    assert torch.isfinite(sched.halt_gate.weight.grad).all()
    assert float(sched.halt_gate.weight.grad.abs().sum().item()) > 0.0


def test_adaptive_halt_decode_early_exit_and_per_loop_keys() -> None:
    register_builtin_plugins()
    torch.manual_seed(5)
    spec = _make_loop_graph(
        steps=["attn_0", "mlp_0"],
        schedule_plugin="adaptive_halt",
        schedule_config={
            "d_model": 32,
            "max_loops": 4,
            "halt_threshold": 0.5,
            "ponder_weight": 0.01,
        },
    )
    model = build_model(spec, mode="eval")
    sched = model.depth_schedule
    assert isinstance(sched, AdaptiveHaltSchedule)
    tokens = torch.randint(0, 64, (2, 5))

    # Force immediate halt on loop 0: output & mean_loops freeze at loop 0,
    # while all 4 loop caches stay populated (length 5) for chunk invariance.
    with torch.no_grad():
        sched.halt_gate.weight.zero_()
        sched.halt_gate.bias.fill_(100.0)
        out_early, state_early = model(tokens, None, ExecContext(mode="decode", seq_len=5))
    assert state_early is not None
    assert sched.last_mean_loops == 1.0
    early_attn_keys = sorted(k for k in state_early.states if "attn_0" in k)
    assert early_attn_keys == [
        "loop0:step0:attn_0",
        "loop1:step0:attn_0",
        "loop2:step0:attn_0",
        "loop3:step0:attn_0",
    ]
    for key in early_attn_keys:
        k_cache, v_cache = state_early.node_state(key)
        assert k_cache.size(2) == 5
        assert v_cache.size(2) == 5

    # Compare frozen loop-0 output against a 1-loop sequential run.
    with torch.no_grad():
        x_enc, _ = model.encoder(tokens, None, ExecContext(mode="eval", seq_len=5))
        h1, _ = model.nodes["attn_0"](x_enc, None, ExecContext(mode="eval", seq_len=5))
        h1, _ = model.nodes["mlp_0"](h1, None, ExecContext(mode="eval", seq_len=5))
        expected_out, _ = model.readouts["lm"](h1, None, ExecContext(mode="eval", seq_len=5))
    assert torch.allclose(out_early["logits"], expected_out["logits"], atol=1e-5)

    # Force never halt -> runs all 4 loops with unique per_loop keys.
    with torch.no_grad():
        sched.halt_gate.weight.zero_()
        sched.halt_gate.bias.fill_(-100.0)
        _, state_full = model(tokens, None, ExecContext(mode="decode", seq_len=5))
    assert state_full is not None
    assert sched.last_mean_loops == 4.0
    full_attn_keys = sorted(k for k in state_full.states if "attn_0" in k)
    assert full_attn_keys == [
        "loop0:step0:attn_0",
        "loop1:step0:attn_0",
        "loop2:step0:attn_0",
        "loop3:step0:attn_0",
    ]
    for key in full_attn_keys:
        k_cache, v_cache = state_full.node_state(key)
        assert k_cache.size(2) == 5
        assert v_cache.size(2) == 5


def test_adaptive_halt_decode_chunk_invariant_when_early_token_halts() -> None:
    """Token A halting on loop 0 must not alter token B's loop-1+ output or caches."""
    register_builtin_plugins()
    torch.manual_seed(42)
    spec = _make_loop_graph(
        steps=["attn_0", "mlp_0"],
        schedule_plugin="adaptive_halt",
        schedule_config={
            "d_model": 32,
            "max_loops": 3,
            "halt_threshold": 0.5,
            "ponder_weight": 0.01,
        },
    )
    model = build_model(spec, mode="eval")
    sched = model.depth_schedule
    assert isinstance(sched, AdaptiveHaltSchedule)

    # Construct a sequence where token 0 strictly halts at loop 0 and another runs deeper.
    tokens = torch.randint(0, 64, (1, 4))
    with torch.no_grad():
        sched.halt_gate.weight.normal_(std=2.0)
        x0, _ = model.encoder(tokens[:, :1], None, ExecContext(mode="decode", seq_len=1))
        h0, _ = model.nodes["attn_0"](x0, None, ExecContext(mode="decode", seq_len=1))
        h0, _ = model.nodes["mlp_0"](h0, None, ExecContext(mode="decode", seq_len=1))
        g0 = float((h0 @ sched.halt_gate.weight.T).item())
        sched.halt_gate.bias.fill_(5.0 - g0)

        # Full chunk decode: [0, 1, 2, 3].
        full_out, full_state = model(tokens, None, ExecContext(mode="decode", seq_len=4))
        full_halt_probs = full_state.halt_probs["depth_schedule"].clone()

        step_loops: list[float] = []
        inc_logits: list[Tensor] = []
        inc_probs: list[Tensor] = []
        inc_state = None
        for t in range(4):
            tok_out, inc_state = model(
                tokens[:, t : t + 1], inc_state, ExecContext(mode="decode", seq_len=1)
            )
            inc_logits.append(tok_out["logits"])
            inc_probs.append(inc_state.halt_probs["depth_schedule"].clone())
            step_loops.append(sched.last_mean_loops)

    assert step_loops[0] == 1.0  # token 0 strictly halted on loop 0
    cat_logits = torch.cat(inc_logits, dim=1)
    cat_probs = torch.cat(inc_probs, dim=1)
    assert torch.allclose(cat_logits, full_out["logits"], atol=1e-5)
    assert torch.allclose(cat_probs, full_halt_probs, atol=1e-5)

    for loop_idx in range(3):
        key = f"loop{loop_idx}:step0:attn_0"
        assert full_state.node_state(key)[0].size(2) == 4
        assert inc_state.node_state(key)[0].size(2) == 4

    # Split [0:1] (halted entirely at loop 0) + [1:4] must match full [0:4].
    with torch.no_grad():
        out_whole, st_whole = model(tokens, None, ExecContext(mode="decode", seq_len=4))
        out_p1, st_split = model(tokens[:, :1], None, ExecContext(mode="decode", seq_len=1))
        assert sched.last_mean_loops == 1.0
        out_p2, st_split = model(tokens[:, 1:], st_split, ExecContext(mode="decode", seq_len=3))

    assert torch.allclose(
        torch.cat([out_p1["logits"], out_p2["logits"]], dim=1),
        out_whole["logits"],
        atol=1e-5,
    )
    for loop_idx in range(3):
        key = f"loop{loop_idx}:step0:attn_0"
        assert st_split.node_state(key)[0].size(2) == 4
        assert st_whole.node_state(key)[0].size(2) == 4

    # Mixed-halt check: force token 0 to halt at loop 0 and token 1 to run >1 loop,
    # directly reproducing the Greptile P1 scenario ([A, B] vs [A] then [B]).
    with torch.no_grad():
        sched.halt_gate.bias.zero_()
        x01, _ = model.encoder(tokens[:, :2], None, ExecContext(mode="decode", seq_len=2))
        h01, _ = model.nodes["attn_0"](x01, None, ExecContext(mode="decode", seq_len=2))
        h01, _ = model.nodes["mlp_0"](h01, None, ExecContext(mode="decode", seq_len=2))
        # Direction aligned with (h01[0] - h01[1]) guarantees opposite signs on loop 0.
        diff = h01[:, 0:1, :] - h01[:, 1:2, :]
        sched.halt_gate.weight.copy_(5.0 * diff.squeeze(1) / diff.norm())
        mid = 0.5 * float(((h01[:, 0:1, :] + h01[:, 1:2, :]) @ sched.halt_gate.weight.T).item())
        sched.halt_gate.bias.fill_(-mid)

        out_ab, st_ab = model(tokens[:, :2], None, ExecContext(mode="decode", seq_len=2))
        loops_ab = sched.last_mean_loops
        out_a, st_sep = model(tokens[:, :1], None, ExecContext(mode="decode", seq_len=1))
        loops_a = sched.last_mean_loops
        out_b, st_sep = model(tokens[:, 1:2], st_sep, ExecContext(mode="decode", seq_len=1))
        loops_b = sched.last_mean_loops

    assert loops_a == 1.0
    assert loops_b > 1.0
    assert loops_ab == pytest.approx(0.5 * (loops_a + loops_b))
    assert torch.allclose(torch.cat([out_a["logits"], out_b["logits"]], dim=1), out_ab["logits"], atol=1e-5)
    for loop_idx in range(3):
        key = f"loop{loop_idx}:step0:attn_0"
        assert st_ab.node_state(key)[0].size(2) == 2
        assert st_sep.node_state(key)[0].size(2) == 2


def test_adaptive_halt_accumulates_moe_aux_loss_across_loops() -> None:
    register_builtin_plugins()
    torch.manual_seed(6)
    spec = _make_loop_graph(
        steps=["moe_0"],
        schedule_plugin="adaptive_halt",
        schedule_config={
            "d_model": 32,
            "max_loops": 3,
            "halt_threshold": 0.5,
            "ponder_weight": 0.02,
        },
        extra_nodes={
            "moe_0": NodeSpec(
                plugin="moe_routed",
                kind="channel",
                config={
                    "d_model": 32,
                    "n_experts": 4,
                    "top_k": 2,
                    "expert_expansion": 2,
                    "activation": "gelu",
                },
                precision="fp32",
                placement="cpu",
            )
        },
    )
    model = build_model(spec, mode="train")

    recorded: list[Tensor] = []
    orig_forward = model.nodes["moe_0"].forward

    def _spy(x: Tensor, state: None, ctx: ExecContext) -> tuple[Tensor, None]:
        out, st = orig_forward(x, state, ctx)
        assert isinstance(model.nodes["moe_0"].last_aux_loss, Tensor)
        recorded.append(model.nodes["moe_0"].last_aux_loss.detach().clone())
        return out, st

    model.nodes["moe_0"].forward = _spy  # type: ignore[method-assign]

    tokens = torch.randint(0, 64, (2, 4))
    out, _ = model(tokens, None, ExecContext(mode="train", seq_len=4))
    assert len(recorded) == 3
    assert "nodes.moe_0" in model.last_aux_losses
    assert "depth_schedule" in model.last_aux_losses
    assert torch.allclose(model.last_aux_losses["nodes.moe_0"], sum(recorded), atol=1e-6)
    (out["logits"].mean() + model.last_aux_losses["nodes.moe_0"] + model.last_aux_losses["depth_schedule"]).backward()


def test_halt_uncertainty_readout_shapes_and_bounds() -> None:
    torch.manual_seed(7)
    head = HaltUncertaintyReadout(d_model=32)
    x = torch.randn(2, 7, 32, requires_grad=True)
    out, state = head(x, None, ExecContext(mode="eval", seq_len=7))
    assert state is None
    assert set(out.keys()) == {"halt_logits", "halt_prob"}
    assert out["halt_logits"].shape == (2, 7, 1)
    assert out["halt_prob"].shape == (2, 7, 1)
    assert torch.all((out["halt_prob"] > 0.0) & (out["halt_prob"] < 1.0))
    assert torch.allclose(out["halt_prob"], torch.sigmoid(out["halt_logits"]), atol=1e-6)

    out["halt_prob"].mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_modular_model_count_params_reflects_loops_in_active_not_distinct() -> None:
    register_builtin_plugins()
    spec = _make_loop_graph(
        steps=["attn_0", "mlp_0"],
        schedule_plugin="damped_loop",
        schedule_config={"loops": 3, "damping": 0.5, "cache_policy": "per_loop"},
    )
    model = build_model(spec, mode="eval")
    counts = model.count_params()

    attn_params = sum(p.numel() for p in model.nodes["attn_0"].parameters())
    mlp_params = sum(p.numel() for p in model.nodes["mlp_0"].parameters())
    enc_params = sum(p.numel() for p in model.encoder.parameters())
    ro_params = sum(p.numel() for p in model.readouts["lm"].parameters())

    expected_distinct = enc_params + attn_params + mlp_params + ro_params
    expected_active = enc_params + 3 * (attn_params + mlp_params) + ro_params
    assert counts["distinct"] == expected_distinct
    assert counts["active_per_token"] == expected_active

    spec_ah = _make_loop_graph(
        steps=["attn_0", "mlp_0"],
        schedule_plugin="adaptive_halt",
        schedule_config={"d_model": 32, "max_loops": 4},
        extra_readouts={
            "halt": NodeSpec(
                plugin="halt_head",
                kind="readout",
                config={"d_model": 32},
                precision="fp32",
                placement="cpu",
            )
        },
    )
    model_ah = build_model(spec_ah, mode="eval")
    counts_ah = model_ah.count_params()
    gate_params = sum(p.numel() for p in model_ah.depth_schedule.parameters())
    halt_ro_params = sum(p.numel() for p in model_ah.readouts["halt"].parameters())
    assert counts_ah["distinct"] == enc_params + attn_params + mlp_params + gate_params + ro_params + halt_ro_params
    assert (
        counts_ah["active_per_token"]
        == enc_params + 4 * (gate_params + attn_params + mlp_params) + ro_params + halt_ro_params
    )


def test_registry_and_estimators_exact() -> None:
    local = PluginRegistry()
    register_builtin_plugins(local)

    for key in [
        ("depth", "damped_loop"),
        ("depth", "adaptive_halt"),
        ("readout", "halt_head"),
    ]:
        meta, _ = local.get(*key)
        assert meta.kind == key[0]
        assert meta.name == key[1]
        assert local.get_estimator(*key) is not None

    d_est = local.get_estimator("depth", "damped_loop")
    assert d_est is not None
    assert d_est({"steps": ["a"], "loops": 3}, "fp32").param_count == 0.0

    ah_est = local.get_estimator("depth", "adaptive_halt")
    assert ah_est is not None
    ah_mod = AdaptiveHaltSchedule(steps=["a"], d_model=48, max_loops=4)
    ah_actual = sum(p.numel() for p in ah_mod.parameters())
    assert ah_est({"d_model": 48}, "fp32").param_count == float(ah_actual)

    hh_est = local.get_estimator("readout", "halt_head")
    assert hh_est is not None
    hh_mod = HaltUncertaintyReadout(d_model=48)
    hh_actual = sum(p.numel() for p in hh_mod.parameters())
    assert hh_est({"d_model": 48}, "fp32").param_count == float(hh_actual)

    with pytest.raises(ValueError):
        ah_est({"d_model": 0}, "fp32")
    with pytest.raises(ValueError):
        hh_est({"d_model": -4}, "fp32")


def test_validate_graph_scales_loop_state_and_includes_depth_schedule_weights() -> None:
    from pathlib import Path

    from farabi.core.graph import load_graph_spec, validate_graph_with_estimate
    from farabi.profiles import load_profile
    from farabi.profiles.estimate import MIB

    repo_root = Path(__file__).resolve().parents[2]
    profile_8gb = load_profile(repo_root / "profiles" / "8gb-laptop.yaml")
    local = PluginRegistry()
    register_builtin_plugins(local)

    # Shipped micro-looped-transformer: 2 attn nodes * 2 loops * 2.0 MiB = 8.0 MiB.
    looped_spec = load_graph_spec(repo_root / "configs" / "graphs" / "micro-looped-transformer.yaml")
    errors, est_looped = validate_graph_with_estimate(
        looped_spec, profile_8gb, mode="eval", registry=local
    )
    assert errors == []
    assert est_looped is not None
    assert est_looped.state_mib == pytest.approx(8.0)

    # damped_loop with cache_policy "first" or "last" keeps 1x state.
    for policy in ("first", "last"):
        spec_1x = _make_loop_graph(
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            steps=["attn_0", "mlp_0"],
            schedule_plugin="damped_loop",
            schedule_config={"loops": 3, "damping": 0.5, "cache_policy": policy},
            precision="bf16",
            placement="cuda:0",
        )
        spec_1x.encoder.config["max_seq_len"] = profile_8gb.target_context
        # attn_0: 2 * n_kv_heads(2) * head_dim(8) * 2 bytes = 64 bytes/tok
        expected_1x_state_mib = (64 * profile_8gb.target_context) / MIB
        errs, est = validate_graph_with_estimate(
            spec_1x, profile_8gb, mode="eval", registry=local
        )
        assert errs == []
        assert est is not None
        assert est.state_mib == pytest.approx(expected_1x_state_mib)

    # adaptive_halt max_loops=3 reports 3x state AND includes halt_gate (d_model + 1) params.
    spec_ah = _make_loop_graph(
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        steps=["attn_0", "mlp_0"],
        schedule_plugin="adaptive_halt",
        schedule_config={"d_model": 32, "max_loops": 3},
        precision="bf16",
        placement="cuda:0",
    )
    spec_ah.encoder.config["max_seq_len"] = profile_8gb.target_context
    spec_seq = _make_loop_graph(
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        steps=["attn_0", "mlp_0"],
        schedule_plugin="sequential",
        schedule_config={},
        precision="bf16",
        placement="cuda:0",
    )
    spec_seq.encoder.config["max_seq_len"] = profile_8gb.target_context
    errs_seq, est_seq = validate_graph_with_estimate(
        spec_seq, profile_8gb, mode="eval", registry=local
    )
    errs_ah, est_ah = validate_graph_with_estimate(
        spec_ah, profile_8gb, mode="eval", registry=local
    )
    assert errs_seq == [] and errs_ah == []
    assert est_seq is not None and est_ah is not None
    assert est_ah.state_mib == pytest.approx(3.0 * est_seq.state_mib)
    expected_gate_bytes_mib = ((32 + 1) * 2.0) / MIB
    assert est_ah.weights_mib == pytest.approx(est_seq.weights_mib + expected_gate_bytes_mib)
    assert "depth_schedule" in est_ah.breakdown

    # Repeated node IDs in steps allocate separate step{idx}:{node_id} slots even for
    # damped_loop cache_policy in ("first", "last") and sequential schedules.
    expected_1x_state_mib = (64 * profile_8gb.target_context) / MIB
    for sched_plugin, sched_cfg in (
        ("damped_loop", {"loops": 3, "damping": 0.5, "cache_policy": "first"}),
        ("damped_loop", {"loops": 3, "damping": 0.5, "cache_policy": "last"}),
        ("sequential", {}),
    ):
        spec_rep = _make_loop_graph(
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            steps=["attn_0", "mlp_0", "attn_0", "mlp_0"],
            schedule_plugin=sched_plugin,
            schedule_config=sched_cfg,
            precision="bf16",
            placement="cuda:0",
        )
        spec_rep.encoder.config["max_seq_len"] = profile_8gb.target_context
        errs_rep, est_rep = validate_graph_with_estimate(
            spec_rep, profile_8gb, mode="eval", registry=local
        )
        assert errs_rep == []
        assert est_rep is not None
        assert est_rep.state_mib == pytest.approx(2.0 * expected_1x_state_mib)


@pytest.mark.parametrize(
    ("sched_plugin", "sched_cfg", "match"),
    [
        ("damped_loop", {"loops": 0, "damping": 0.5, "cache_policy": "per_loop"}, "loops"),
        ("damped_loop", {"loops": True, "damping": 0.5, "cache_policy": "per_loop"}, "loops"),
        ("damped_loop", {"loops": 2, "damping": 1.5, "cache_policy": "per_loop"}, "damping"),
        ("damped_loop", {"loops": 2, "damping": 10**400, "cache_policy": "per_loop"}, "damping"),
        ("damped_loop", {"loops": 2, "damping": 0.5, "cache_policy": "bogus"}, "cache_policy"),
        ("adaptive_halt", {"d_model": 32, "max_loops": 0}, "max_loops"),
        ("adaptive_halt", {"d_model": 32, "max_loops": True}, "max_loops"),
        ("adaptive_halt", {"d_model": 32, "halt_threshold": 0.0}, "halt_threshold"),
        ("adaptive_halt", {"d_model": 32, "halt_threshold": 1.5}, "halt_threshold"),
        ("adaptive_halt", {"d_model": 32, "ponder_weight": -0.01}, "ponder_weight"),
        ("adaptive_halt", {"d_model": 32, "ponder_weight": 10**400}, "ponder_weight"),
    ],
)
def test_validate_graph_rejects_invalid_loop_schedule_config(
    sched_plugin: str, sched_cfg: dict[str, object], match: str
) -> None:
    from pathlib import Path

    from farabi.core.graph import validate_graph_with_estimate
    from farabi.profiles import load_profile

    repo_root = Path(__file__).resolve().parents[2]
    profile_8gb = load_profile(repo_root / "profiles" / "8gb-laptop.yaml")
    local = PluginRegistry()
    register_builtin_plugins(local)

    spec = _make_loop_graph(
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        steps=["attn_0", "mlp_0"],
        schedule_plugin=sched_plugin,
        schedule_config=sched_cfg,
        precision="bf16",
        placement="cuda:0",
    )
    spec.encoder.config["max_seq_len"] = profile_8gb.target_context
    errors, estimate = validate_graph_with_estimate(
        spec, profile_8gb, mode="eval", registry=local
    )
    assert estimate is None
    assert any(match in err for err in errors), f"expected {match!r} in {errors}"
