"""Tests for baseline dual-mode Transformer plugins and plugin registration."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from farabi.core.contracts import ExecContext
from farabi.core.registry import REGISTRY, PluginRegistry
from farabi.core.state import CoreState
from farabi.plugins import register_builtin_plugins
from farabi.plugins.channels.mlp import DenseMLP
from farabi.plugins.depth.sequential import SequentialSchedule
from farabi.plugins.encoders.byte import ByteEncoder
from farabi.plugins.mixers.softmax_attn import SoftmaxAttention
from farabi.plugins.readouts.lm_head import LMHead

FORBIDDEN_ROOTS = {"transformers", "bitsandbytes"}
PLUGINS_DIR = Path(__file__).resolve().parents[2] / "src" / "farabi" / "plugins"


def _imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            roots.add(node.module.split(".", 1)[0])
    return roots


def test_softmax_attn_full_vs_incremental_parity() -> None:
    torch.manual_seed(0)
    attn = SoftmaxAttention(d_model=64, n_heads=4, n_kv_heads=2)
    attn.eval()

    x = torch.randn(2, 12, 64)
    train_ctx = ExecContext(mode="train", seq_len=12, causal=True)
    full_out, full_state = attn(x, None, train_ctx)
    assert full_state is None
    assert full_out.shape == (2, 12, 64)

    prefill_ctx = ExecContext(mode="decode", seq_len=5, causal=True)
    out_prefill, kv = attn(x[:, :5], None, prefill_ctx)
    assert kv is not None
    assert kv[0].shape == (2, 2, 5, 16)
    assert kv[1].shape == (2, 2, 5, 16)

    chunks = [out_prefill]
    step_ctx = ExecContext(mode="decode", seq_len=1, causal=True)
    for t in range(5, 12):
        out_t, kv = attn(x[:, t : t + 1], kv, step_ctx)
        chunks.append(out_t)

    inc_out = torch.cat(chunks, dim=1)
    assert torch.allclose(full_out, inc_out, atol=1e-5, rtol=1e-5)


def test_softmax_attn_chunked_incremental_decode_parity() -> None:
    torch.manual_seed(7)
    attn = SoftmaxAttention(d_model=64, n_heads=4, n_kv_heads=2, bias=True)
    attn.eval()

    x = torch.randn(2, 12, 64)
    full_out, _ = attn(x, None, ExecContext(mode="eval", seq_len=12, causal=True))

    out_0, kv = attn(x[:, :4], None, ExecContext(mode="decode", seq_len=4, causal=True))
    out_1, kv = attn(x[:, 4:8], kv, ExecContext(mode="decode", seq_len=4, causal=True))
    out_2, kv = attn(x[:, 8:12], kv, ExecContext(mode="decode", seq_len=4, causal=True))

    inc_out = torch.cat([out_0, out_1, out_2], dim=1)
    assert torch.allclose(full_out, inc_out, atol=1e-5, rtol=1e-5)


def test_softmax_attn_state_none_supports_backward() -> None:
    torch.manual_seed(1)
    attn = SoftmaxAttention(d_model=64, n_heads=4, n_kv_heads=2)
    x = torch.randn(2, 8, 64, requires_grad=True)
    ctx = ExecContext(mode="train", seq_len=8, causal=True)

    out, state = attn(x, None, ctx)
    assert state is None
    loss = out.sum()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in attn.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


@pytest.mark.parametrize("activation", ["gelu", "swiglu"])
def test_dense_mlp_gelu_and_swiglu_shapes_and_backward(activation: str) -> None:
    torch.manual_seed(2)
    mlp = DenseMLP(d_model=32, expansion=4, activation=activation)  # type: ignore[arg-type]
    x = torch.randn(2, 6, 32, requires_grad=True)
    ctx = ExecContext(mode="train", seq_len=6)

    out, state = mlp(x, None, ctx)
    assert state is None
    assert out.shape == (2, 6, 32)

    loss = out.sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in mlp.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


def test_lm_head_logits_to_keep_slices_before_matmul() -> None:
    torch.manual_seed(3)
    head = LMHead(d_model=32, vocab_size=64)
    head.eval()
    x = torch.randn(2, 7, 32)

    full_out, full_state = head(x, None, ExecContext(mode="eval", seq_len=7))
    assert full_state is None
    assert full_out["logits"].shape == (2, 7, 64)

    seen_shapes: list[tuple[int, ...]] = []
    real_linear = F.linear

    def _spy_linear(inp: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None):
        seen_shapes.append(tuple(inp.shape))
        return real_linear(inp, weight, bias)

    with patch("farabi.plugins.readouts.lm_head.F.linear", side_effect=_spy_linear):
        last_out, last_state = head(
            x, None, ExecContext(mode="eval", seq_len=7, logits_to_keep=1)
        )

    assert last_state is None
    assert seen_shapes == [(2, 1, 32)]
    assert last_out["logits"].shape == (2, 1, 64)
    assert torch.allclose(last_out["logits"], full_out["logits"][:, -1:, :], atol=1e-5, rtol=1e-5)

    tied = torch.nn.Parameter(torch.randn(64, 32))
    tied_head = LMHead(d_model=32, vocab_size=64, tied_weight=tied)
    assert tied_head.weight is tied


def test_byte_encoder_positions_match_incremental() -> None:
    torch.manual_seed(4)
    enc = ByteEncoder(vocab_size=256, d_model=32, max_seq_len=64)
    enc.eval()

    tokens = torch.arange(8, dtype=torch.long).unsqueeze(0)
    full_out, full_step = enc(tokens, None, ExecContext(mode="eval", seq_len=8))
    assert full_step == 8

    part_a, step_a = enc(tokens[:, :4], None, ExecContext(mode="decode", seq_len=4))
    assert step_a == 4
    part_b, step_b = enc(tokens[:, 4:8], step_a, ExecContext(mode="decode", seq_len=4))
    assert step_b == 8

    inc_out = torch.cat([part_a, part_b], dim=1)
    assert torch.allclose(full_out, inc_out, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="max_seq_len"):
        enc(tokens[:, :1], 64, ExecContext(mode="decode", seq_len=1))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"embed_scale": 0.0},
        {"embed_scale": -1.0},
        {"init_std": True},
        {"embed_scale": False},
    ],
)
def test_byte_encoder_rejects_invalid_scale_and_bool_args(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ByteEncoder(vocab_size=256, d_model=32, max_seq_len=64, **kwargs)


def test_modular_model_initial_ce_loss_near_ln_vocab() -> None:
    from farabi.core.graph import build_model
    from farabi.micro.blocks import build_baseline_graph_spec

    torch.manual_seed(0)
    register_builtin_plugins()
    spec = build_baseline_graph_spec(
        vocab=256,
        d_model=128,
        n_layers=4,
        n_heads=4,
        max_seq_len=128,
        precision="fp32",
        placement="cpu",
    )
    model = build_model(spec, mode="eval")
    model.eval()
    tokens = torch.randint(0, 256, (2, 17))
    x, y = tokens[:, :-1], tokens[:, 1:]
    with torch.no_grad():
        out, _ = model(x, state=None, ctx=ExecContext(mode="eval", seq_len=x.size(1)))
        loss = F.cross_entropy(out["logits"].reshape(-1, 256), y.reshape(-1)).item()
    assert loss < 12.0, f"Expected initial CE loss near ln(256) (~5.55-9), got {loss:.2f}"


def test_sequential_schedule_passes_per_node_state() -> None:
    torch.manual_seed(5)
    nodes = torch.nn.ModuleDict(
        {
            "attn_0": SoftmaxAttention(d_model=32, n_heads=4, n_kv_heads=2),
            "mlp_0": DenseMLP(d_model=32, expansion=2, activation="swiglu"),
        }
    )
    nodes.eval()
    schedule = SequentialSchedule(steps=["attn_0", "mlp_0"])

    x = torch.randn(2, 9, 32)
    full_out, full_state = schedule.forward_nodes(
        nodes, x, None, ExecContext(mode="eval", seq_len=9)
    )
    assert full_state is None

    state = CoreState()
    out_a, state = schedule.forward_nodes(
        nodes, x[:, :4], state, ExecContext(mode="decode", seq_len=4)
    )
    assert state is not None
    assert state.node_state("attn_0") is not None
    assert state.node_state("mlp_0") is None

    out_b, state = schedule.forward_nodes(
        nodes, x[:, 4:], state, ExecContext(mode="decode", seq_len=5)
    )
    inc_out = torch.cat([out_a, out_b], dim=1)
    assert torch.allclose(full_out, inc_out, atol=1e-5, rtol=1e-5)


def test_sequential_schedule_repeated_stateful_node_keeps_kv_parity() -> None:
    torch.manual_seed(7)
    nodes = torch.nn.ModuleDict(
        {
            "attn_0": SoftmaxAttention(d_model=32, n_heads=4, n_kv_heads=2),
            "mlp_0": DenseMLP(d_model=32, expansion=2, activation="gelu"),
        }
    )
    nodes.eval()
    schedule = SequentialSchedule(steps=["attn_0", "mlp_0", "attn_0", "mlp_0"])

    x = torch.randn(2, 9, 32)
    full_out, _ = schedule.forward_nodes(
        nodes, x, None, ExecContext(mode="eval", seq_len=9)
    )

    state = CoreState()
    out_a, state = schedule.forward_nodes(
        nodes, x[:, :4], state, ExecContext(mode="decode", seq_len=4)
    )
    out_b, state = schedule.forward_nodes(
        nodes, x[:, 4:], state, ExecContext(mode="decode", seq_len=5)
    )
    inc_out = torch.cat([out_a, out_b], dim=1)
    assert torch.allclose(full_out, inc_out, atol=1e-5, rtol=1e-5)


def test_register_builtin_plugins_idempotent() -> None:
    register_builtin_plugins()
    register_builtin_plugins()

    described = REGISTRY.describe()
    encoded = json.dumps(described)
    decoded = json.loads(encoded)
    keys = {(entry["kind"], entry["name"]) for entry in decoded}
    expected = {
        ("encoder", "byte"),
        ("mixer", "softmax_attn"),
        ("channel", "mlp"),
        ("depth", "sequential"),
        ("readout", "lm_head"),
    }
    assert expected.issubset(keys)

    local = PluginRegistry()
    register_builtin_plugins(local)
    first_keys = {(entry["kind"], entry["name"]) for entry in local.describe()}
    register_builtin_plugins(local)
    second_keys = {(entry["kind"], entry["name"]) for entry in local.describe()}
    assert second_keys == first_keys
    assert expected.issubset(second_keys)

    _, attn_factory = local.get("mixer", "softmax_attn")
    assert isinstance(attn_factory(d_model=32, n_heads=4, n_kv_heads=2), SoftmaxAttention)


def test_plugins_have_no_hf_or_bnb_imports() -> None:
    py_files = sorted(PLUGINS_DIR.rglob("*.py"))
    assert py_files, f"No Python files found under {PLUGINS_DIR}"

    violations: dict[str, list[str]] = {}
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        bad = sorted(_imported_roots(tree) & FORBIDDEN_ROOTS)
        if bad:
            violations[str(py_file.relative_to(PLUGINS_DIR))] = bad

    assert not violations, f"Forbidden imports in src/farabi/plugins/: {violations}"
