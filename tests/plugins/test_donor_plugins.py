"""Tests for pure-PyTorch donor-compatible plugins (RMSNorm, token_embed, rope_attn, rms_swiglu, rms_lm_head)."""

from __future__ import annotations

import pytest
import torch

from farabi.core.contracts import ExecContext
from farabi.core.graph import GraphSpec, NodeSpec, build_model, validate_graph_with_estimate
from farabi.core.registry import PluginRegistry
from farabi.core.state import CoreState
from farabi.plugins import register_builtin_plugins
from farabi.profiles import HardwareProfile


def test_rmsnorm_matches_fp32_reference_under_bf16() -> None:
    from farabi.plugins.norms import RMSNorm

    torch.manual_seed(0)
    d_model = 64
    eps = 1e-6

    # fp32 exact check.
    norm_f32 = RMSNorm(d_model, eps=eps)
    with torch.no_grad():
        norm_f32.weight.copy_(torch.randn(d_model))
    x_f32 = torch.randn(2, 5, d_model, dtype=torch.float32)
    ref_f32 = norm_f32.weight * (
        x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + eps)
    )
    out_f32 = norm_f32(x_f32)
    assert out_f32.dtype == torch.float32
    assert torch.allclose(out_f32, ref_f32, atol=1e-6, rtol=1e-6)

    # bf16 input & weight: variance computed in fp32, output cast back to bf16.
    norm_bf16 = RMSNorm(d_model, eps=eps).to(dtype=torch.bfloat16)
    with torch.no_grad():
        norm_bf16.weight.copy_(norm_f32.weight.to(torch.bfloat16))
    x_bf16 = x_f32.to(torch.bfloat16) * 1e2  # large magnitude stresses fp32 variance
    x_var = x_bf16.to(torch.float32).pow(2).mean(-1, keepdim=True)
    ref_bf16 = norm_bf16.weight * (x_bf16.to(torch.float32) * torch.rsqrt(x_var + eps)).to(
        torch.bfloat16
    )
    out_bf16 = norm_bf16(x_bf16)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()
    assert torch.equal(out_bf16, ref_bf16)

    # Also returns input dtype if weight stays fp32 while input is bf16.
    out_mixed = norm_f32(x_bf16)
    assert out_mixed.dtype == torch.bfloat16
    assert torch.isfinite(out_mixed).all()

    for bad_eps in (0.0, -1e-6, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            RMSNorm(d_model, eps=bad_eps)  # type: ignore[arg-type]
    for bad_dim in (0, -8, True, 4.0):
        with pytest.raises(ValueError):
            RMSNorm(bad_dim)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("qkv_bias", "o_bias", "head_dim", "rope_theta"),
    [
        (True, False, None, 1_000_000.0),  # Qwen2-style
        (False, False, None, 500_000.0),  # Llama-style
        (True, False, 24, 10_000.0),  # explicit non-default head_dim (4 * 24 != 64)
        (False, True, 12, 10_000.0),  # explicit smaller head_dim + o_bias
    ],
)
def test_rope_attn_full_vs_chunked_and_token_by_token_parity(
    qkv_bias: bool,
    o_bias: bool,
    head_dim: int | None,
    rope_theta: float,
) -> None:
    from farabi.plugins.mixers.rope_attn import RoPEAttention

    torch.manual_seed(17)
    attn = RoPEAttention(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=head_dim,
        qkv_bias=qkv_bias,
        o_bias=o_bias,
        rope_theta=rope_theta,
    )
    attn.eval()

    # Ensure zero persistent RoPE buffers pollute state_dict.
    sd_keys = set(attn.state_dict().keys())
    expected_keys = {"norm.weight", "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"}
    if qkv_bias:
        expected_keys |= {"q_proj.bias", "k_proj.bias", "v_proj.bias"}
    if o_bias:
        expected_keys.add("o_proj.bias")
    assert sd_keys == expected_keys

    x = torch.randn(2, 7, 64)
    with torch.no_grad():
        full_out, full_state = attn(x, state=None, ctx=ExecContext(mode="eval", seq_len=7))
        assert full_state is None

        # Chunked decode: [0:3] + [3:7]
        c1, st = attn(x[:, :3], state=None, ctx=ExecContext(mode="decode", seq_len=3))
        assert st is not None and st[0].size(2) == 3
        c2, st = attn(x[:, 3:7], state=st, ctx=ExecContext(mode="decode", seq_len=4))
        assert st is not None and st[0].size(2) == 7
        chunked_out = torch.cat([c1, c2], dim=1)

        # Token-by-token decode
        tok_chunks = []
        tok_st = None
        for t in range(7):
            step_out, tok_st = attn(
                x[:, t : t + 1], state=tok_st, ctx=ExecContext(mode="decode", seq_len=1)
            )
            tok_chunks.append(step_out)
        tok_out = torch.cat(tok_chunks, dim=1)

    assert torch.allclose(full_out, chunked_out, atol=1e-5, rtol=1e-5)
    assert torch.allclose(full_out, tok_out, atol=1e-5, rtol=1e-5)


def test_rope_attn_handles_seq_len_zero_and_bad_config() -> None:
    from farabi.plugins.mixers.rope_attn import RoPEAttention

    attn = RoPEAttention(d_model=64, n_heads=4, n_kv_heads=2, qkv_bias=True, o_bias=False)
    empty = torch.randn(2, 0, 64)

    out_eval, st_eval = attn(empty, state=None, ctx=ExecContext(mode="eval", seq_len=0))
    assert out_eval.shape == (2, 0, 64)
    assert st_eval is None

    out_dec, st_dec = attn(empty, state=None, ctx=ExecContext(mode="decode", seq_len=0))
    assert out_dec.shape == (2, 0, 64)
    assert st_dec is not None
    assert st_dec[0].shape == (2, 2, 0, 16)
    assert st_dec[1].shape == (2, 2, 0, 16)

    # Feeding real tokens after an empty decode state still matches full eval.
    x = torch.randn(2, 4, 64)
    with torch.no_grad():
        ref, _ = attn(x, state=None, ctx=ExecContext(mode="eval", seq_len=4))
        after_empty, st_after = attn(x, state=st_dec, ctx=ExecContext(mode="decode", seq_len=4))
        assert st_after is not None and st_after[0].shape == (2, 2, 4, 16)
        assert torch.allclose(ref, after_empty, atol=1e-5, rtol=1e-5)

        # Appending zero tokens to a non-empty cache leaves the cache intact.
        out_empty2, st_empty2 = attn(empty, state=st_after, ctx=ExecContext(mode="decode", seq_len=0))
        assert out_empty2.shape == (2, 0, 64)
        assert st_empty2 is not None and st_empty2[0].shape == (2, 2, 4, 16)

    for kwargs in (
        {"d_model": 64, "n_heads": 4, "rope_theta": 0.0},
        {"d_model": 64, "n_heads": 4, "rope_theta": -10000.0},
        {"d_model": 64, "n_heads": 4, "rope_theta": float("inf")},
        {"d_model": 64, "n_heads": 4, "rms_norm_eps": 0.0},
        {"d_model": 64, "n_heads": 4, "rms_norm_eps": float("nan")},
        {"d_model": 64, "n_heads": 4, "head_dim": 0},
        {"d_model": 64, "n_heads": 4, "head_dim": 15},  # odd head_dim invalid for rotate_half
        {"d_model": 64, "n_heads": 4, "n_kv_heads": 3},
        {"d_model": 65, "n_heads": 4},
    ):
        with pytest.raises(ValueError):
            RoPEAttention(**kwargs)


def test_rms_swiglu_non_integer_intermediate_size() -> None:
    from farabi.plugins.channels.rms_swiglu import RMSSwiGLUMLP

    torch.manual_seed(3)
    mlp = RMSSwiGLUMLP(d_model=64, intermediate_size=172, rms_norm_eps=1e-6)
    x = torch.randn(2, 5, 64, requires_grad=True)
    y, state = mlp(x, state=None, ctx=ExecContext(mode="train", seq_len=5))
    assert state is None
    assert y.shape == (2, 5, 64)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert set(mlp.state_dict().keys()) == {
        "norm.weight",
        "gate_proj.weight",
        "up_proj.weight",
        "down_proj.weight",
    }

    registry = register_builtin_plugins(PluginRegistry())
    estimator = registry.get_estimator("channel", "rms_swiglu")
    assert estimator is not None
    hint = estimator({"d_model": 64, "intermediate_size": 172}, "bf16")
    assert hint.param_count == sum(p.numel() for p in mlp.parameters())
    assert hint.state_bytes_per_token == 0.0


def test_rms_lm_head_tied_and_untied_logits_to_keep() -> None:
    from farabi.plugins.readouts.rms_lm_head import RMSLMHead

    torch.manual_seed(5)
    embed_w = torch.nn.Parameter(torch.randn(128, 64))
    tied_head = RMSLMHead(d_model=64, vocab_size=128, tied_weight=embed_w)
    assert tied_head.weight is embed_w

    untied_head = RMSLMHead(d_model=64, vocab_size=128)
    assert untied_head.weight is not embed_w

    x = torch.randn(2, 6, 64)
    with torch.no_grad():
        full_out, full_st = tied_head(x, state=None, ctx=ExecContext(mode="eval", seq_len=6))
        keep_out, keep_st = tied_head(
            x, state=None, ctx=ExecContext(mode="eval", seq_len=6, logits_to_keep=2)
        )
    assert full_st is None and keep_st is None
    assert full_out["logits"].shape == (2, 6, 128)
    assert keep_out["logits"].shape == (2, 2, 128)
    assert torch.allclose(keep_out["logits"], full_out["logits"][:, -2:, :], atol=1e-6)

    with pytest.raises(ValueError, match="logits_to_keep"):
        tied_head(x, state=None, ctx=ExecContext(mode="eval", seq_len=6, logits_to_keep=0))

    registry = register_builtin_plugins(PluginRegistry())
    estimator = registry.get_estimator("readout", "rms_lm_head")
    assert estimator is not None
    tied_hint = estimator(
        {"d_model": 64, "vocab_size": 128, "tied_from": "encoder.embed.weight"}, "bf16"
    )
    untied_hint = estimator({"d_model": 64, "vocab_size": 128}, "bf16")
    assert tied_hint.param_count == sum(p.numel() for p in tied_head.norm.parameters())
    assert untied_hint.param_count == sum(p.numel() for p in untied_head.parameters())


def test_donor_plugin_estimators_match_actual_param_counts() -> None:
    registry = register_builtin_plugins(PluginRegistry())
    cases = [
        ("encoder", "token_embed", {"vocab_size": 128, "d_model": 64}),
        (
            "mixer",
            "rope_attn",
            {
                "d_model": 64,
                "n_heads": 4,
                "n_kv_heads": 2,
                "qkv_bias": True,
                "o_bias": False,
                "rope_theta": 1_000_000.0,
                "rms_norm_eps": 1e-6,
            },
        ),
        (
            "mixer",
            "rope_attn",
            {
                "d_model": 64,
                "n_heads": 4,
                "n_kv_heads": 2,
                "head_dim": 24,
                "qkv_bias": False,
                "o_bias": True,
            },
        ),
        ("channel", "rms_swiglu", {"d_model": 64, "intermediate_size": 172}),
        ("readout", "rms_lm_head", {"d_model": 64, "vocab_size": 128}),
    ]
    for kind, name, cfg in cases:
        _, factory = registry.get(kind, name)
        mod = factory(**cfg)
        estimator = registry.get_estimator(kind, name)
        assert estimator is not None
        hint = estimator(cfg, "bf16")
        actual_params = sum(p.numel() for p in mod.parameters())
        assert hint.param_count == float(actual_params), f"Mismatch for {(kind, name, cfg)}"
        if name == "rope_attn":
            head_dim = mod.head_dim
            assert hint.state_bytes_per_token == float(2 * cfg["n_kv_heads"] * head_dim * 2)
        else:
            assert hint.state_bytes_per_token == 0.0

    # End-to-end ModularModel with token_embed + CoreState.step advancement + no max_seq_len rejection.
    spec = GraphSpec(
        schema_version=1,
        id="tiny-donor-graph",
        description="Tiny donor-style graph",
        license="MIT",
        origin="transplant",
        target_profile="16gb-consumer",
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
                    "rope_theta": 1_000_000.0,
                },
                precision="fp32",
                placement="cpu",
            ),
            "mlp_0": NodeSpec(
                plugin="rms_swiglu",
                kind="channel",
                config={"d_model": 64, "intermediate_size": 172},
                precision="fp32",
                placement="cpu",
            ),
        },
        depth_schedule={"plugin": "sequential", "steps": ["attn_0", "mlp_0"]},
        memory=None,
        readouts={
            "lm_head": NodeSpec(
                plugin="rms_lm_head",
                kind="readout",
                config={
                    "d_model": 64,
                    "vocab_size": 128,
                    "tied_from": "encoder.embed.weight",
                },
                precision="fp32",
                placement="cpu",
            )
        },
    )
    large_ctx_profile = HardwareProfile(
        id="big-ctx",
        vram_total_mib=16384,
        torch_usable_mib=16000,
        idle_context_mib=550,
        vram_budget_mib=15000,
        ram_gb=32.0,
        target_context=16384,
        allow_cpu_offload=True,
    )
    errs, est = validate_graph_with_estimate(spec, large_ctx_profile, registry=registry)
    assert errs == []
    assert est is not None

    model = build_model(spec, mode="eval", registry=registry, profile=large_ctx_profile)
    model.eval()
    tokens = torch.randint(0, 128, (2, 6))
    with torch.no_grad():
        full_out, _ = model(tokens, state=None, ctx=ExecContext("eval", seq_len=6))
        p_out, st = model(tokens[:, :3], state=None, ctx=ExecContext("decode", seq_len=3))
        assert isinstance(st, CoreState) and st.step == 3
        d_out, st = model(tokens[:, 3:], state=st, ctx=ExecContext("decode", seq_len=3))
        assert st is not None and st.step == 6
        assert torch.allclose(
            full_out["logits"], torch.cat([p_out["logits"], d_out["logits"]], dim=1), atol=1e-5
        )
