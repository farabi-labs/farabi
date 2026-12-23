"""Tests for dual-mode non-attention sequence mixers: causal_conv and sliding_attn."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from farabi.core.contracts import ExecContext
from farabi.core.graph import GraphSpec, NodeSpec, validate_graph_with_estimate
from farabi.core.registry import PluginRegistry
from farabi.core.state import CoreState
from farabi.plugins import register_builtin_plugins
from farabi.plugins.mixers.causal_conv import CausalConv1dMixer
from farabi.plugins.mixers.gated_deltanet import GatedDeltaNetMixer
from farabi.plugins.mixers.sliding_attn import SlidingWindowAttention
from farabi.profiles import HardwareProfile
from farabi.profiles.estimate import MIB


def _manual_sink_window_attention(
    mixer: SlidingWindowAttention,
    x: torch.Tensor,
) -> torch.Tensor:
    """Independent reference implementation of pre-norm causal sink+window GQA."""
    bsz, seq_len, _ = x.shape
    h = mixer.norm(x)
    q = mixer.q_proj(h).view(bsz, seq_len, mixer.n_heads, mixer.head_dim).transpose(1, 2)
    k = mixer.k_proj(h).view(bsz, seq_len, mixer.n_kv_heads, mixer.head_dim).transpose(1, 2)
    v = mixer.v_proj(h).view(bsz, seq_len, mixer.n_kv_heads, mixer.head_dim).transpose(1, 2)
    if mixer.n_rep > 1:
        k = k.repeat_interleave(mixer.n_rep, dim=1)
        v = v.repeat_interleave(mixer.n_rep, dim=1)

    q_pos = torch.arange(seq_len, device=x.device).unsqueeze(1)
    k_pos = torch.arange(seq_len, device=x.device).unsqueeze(0)
    mask = (k_pos <= q_pos) & (
        (k_pos < mixer.sink_tokens) | ((q_pos - k_pos) < mixer.window_size)
    )

    attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, mixer.d_model)
    return x + mixer.o_proj(attn_out)


def _make_single_mixer_graph(
    plugin: str,
    mixer_cfg: dict,
    *,
    precision: str = "bf16",
    max_seq_len: int = 16384,
) -> GraphSpec:
    return GraphSpec(
        schema_version=1,
        id=f"test-{plugin}",
        description="test graph",
        license="MIT",
        origin="scratch",
        target_profile="test-gpu",
        encoder=NodeSpec(
            plugin="byte",
            kind="encoder",
            config={"vocab_size": 256, "d_model": 32, "max_seq_len": max_seq_len},
            precision=precision,  # type: ignore[arg-type]
            placement="cuda:0",
        ),
        nodes={
            "mix_0": NodeSpec(
                plugin=plugin,
                kind="mixer",
                config=mixer_cfg,
                precision=precision,  # type: ignore[arg-type]
                placement="cuda:0",
            )
        },
        depth_schedule={"plugin": "sequential", "kind": "depth", "steps": ["mix_0"]},
        memory=None,
        readouts={
            "lm": NodeSpec(
                plugin="lm_head",
                kind="readout",
                config={"d_model": 32, "vocab_size": 256},
                precision=precision,  # type: ignore[arg-type]
                placement="cuda:0",
            )
        },
    )


def _make_profile(target_context: int) -> HardwareProfile:
    return HardwareProfile(
        id=f"test-{target_context}",
        vram_total_mib=8192,
        torch_usable_mib=7680,
        idle_context_mib=256,
        vram_budget_mib=7168,
        ram_gb=32.0,
        target_context=target_context,
        allow_cpu_offload=False,
    )


def test_causal_conv_full_vs_incremental_and_chunked_parity() -> None:
    torch.manual_seed(0)
    mixer = CausalConv1dMixer(d_model=32, kernel_size=4, expansion=2, bias=True)
    mixer.eval()

    x = torch.randn(2, 17, 32)
    full_out, full_state = mixer(x, None, ExecContext(mode="eval", seq_len=17, causal=True))
    assert full_state is None
    assert full_out.shape == (2, 17, 32)

    out_prefill, state = mixer(x[:, :5], None, ExecContext(mode="decode", seq_len=5, causal=True))
    assert state is not None
    assert state.shape == (2, 64, 3)

    out_chunk, state = mixer(x[:, 5:9], state, ExecContext(mode="decode", seq_len=4, causal=True))
    assert state is not None
    assert state.shape == (2, 64, 3)

    outputs = [out_prefill, out_chunk]
    step_ctx = ExecContext(mode="decode", seq_len=1, causal=True)
    for t in range(9, 17):
        out_t, state = mixer(x[:, t : t + 1], state, step_ctx)
        assert state is not None
        assert state.shape == (2, 64, 3)
        outputs.append(out_t)

    inc_out = torch.cat(outputs, dim=1)
    assert torch.allclose(full_out, inc_out, atol=1e-5, rtol=1e-5)

    # kernel_size=1 requires no ring buffer state even in decode mode.
    mixer_k1 = CausalConv1dMixer(d_model=32, kernel_size=1, expansion=2, bias=False)
    mixer_k1.eval()
    k1_full, k1_fs = mixer_k1(x, None, ExecContext(mode="eval", seq_len=17))
    k1_a, k1_sa = mixer_k1(x[:, :6], None, ExecContext(mode="decode", seq_len=6))
    k1_b, k1_sb = mixer_k1(x[:, 6:], k1_sa, ExecContext(mode="decode", seq_len=11))
    assert k1_fs is None and k1_sa is None and k1_sb is None
    assert torch.allclose(k1_full, torch.cat([k1_a, k1_b], dim=1), atol=1e-5, rtol=1e-5)


def test_causal_conv_backward_finite_grads() -> None:
    torch.manual_seed(1)
    mixer = CausalConv1dMixer(d_model=32, kernel_size=4, expansion=2, bias=True)
    assert mixer.backend == "torch-fallback"

    x = torch.randn(2, 11, 32, requires_grad=True)
    out, state = mixer(x, None, ExecContext(mode="train", seq_len=11, causal=True))
    assert state is None
    loss = out.pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad.abs().sum().item() > 0.0
    for name, param in mixer.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


def test_sliding_attn_evicts_middle_and_keeps_sinks_plus_window() -> None:
    torch.manual_seed(2)
    mixer = SlidingWindowAttention(
        d_model=32, n_heads=4, n_kv_heads=2, window_size=6, sink_tokens=2, bias=True
    )
    mixer.eval()

    x = torch.randn(2, 20, 32)
    ref_out = _manual_sink_window_attention(mixer, x)
    full_out, full_state = mixer(x, None, ExecContext(mode="eval", seq_len=20, causal=True))
    assert full_state is None
    assert torch.allclose(full_out, ref_out, atol=1e-5, rtol=1e-5)

    state = None
    step_ctx = ExecContext(mode="decode", seq_len=1, causal=True)
    outs = []
    for t in range(20):
        out_t, state = mixer(x[:, t : t + 1], state, step_ctx)
        assert state is not None
        k_cache, v_cache, seen = state
        assert k_cache.size(2) <= 8
        assert v_cache.size(2) <= 8
        assert seen == t + 1
        outs.append(out_t)

    inc_out = torch.cat(outs, dim=1)
    assert torch.allclose(inc_out, ref_out, atol=1e-5, rtol=1e-5)
    assert state is not None
    assert state[0].size(2) == 8
    assert state[1].size(2) == 8


def test_sliding_attn_chunked_decode_no_sinks_and_backward() -> None:
    torch.manual_seed(3)
    mixer = SlidingWindowAttention(
        d_model=32, n_heads=4, n_kv_heads=2, window_size=6, sink_tokens=2, bias=True
    )
    mixer.eval()
    x = torch.randn(2, 20, 32)
    ref_out = _manual_sink_window_attention(mixer, x)

    # Arbitrary chunk sizes crossing the eviction threshold (including chunk > window_size).
    state = None
    chunks = []
    for start, end in ((0, 3), (3, 10), (10, 14), (14, 20)):
        out_c, state = mixer(
            x[:, start:end], state, ExecContext(mode="decode", seq_len=end - start, causal=True)
        )
        assert state is not None
        assert state[0].size(2) <= 8
        assert state[2] == end
        chunks.append(out_c)

    assert torch.allclose(torch.cat(chunks, dim=1), ref_out, atol=1e-5, rtol=1e-5)

    # sink_tokens=0 (pure sliding window) and bias=False.
    no_sink = SlidingWindowAttention(
        d_model=32, n_heads=4, n_kv_heads=4, window_size=5, sink_tokens=0, bias=False
    )
    no_sink.eval()
    ref_no_sink = _manual_sink_window_attention(no_sink, x)
    s_ns = None
    ns_chunks = []
    for start, end in ((0, 4), (4, 9), (9, 20)):
        out_c, s_ns = no_sink(
            x[:, start:end], s_ns, ExecContext(mode="decode", seq_len=end - start, causal=True)
        )
        assert s_ns is not None
        assert s_ns[0].size(2) <= 5
        ns_chunks.append(out_c)
    assert torch.allclose(torch.cat(ns_chunks, dim=1), ref_no_sink, atol=1e-5, rtol=1e-5)

    # Backward with state=None produces finite non-zero gradients.
    mixer.train()
    x_grad = torch.randn(2, 12, 32, requires_grad=True)
    out, st = mixer(x_grad, None, ExecContext(mode="train", seq_len=12, causal=True))
    assert st is None
    out.pow(2).mean().backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()
    for name, param in mixer.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


def test_sliding_attn_and_causal_conv_estimators_scale_o_w_not_o_t() -> None:
    local = PluginRegistry()
    register_builtin_plugins(local)

    conv_cfg = {"d_model": 32, "kernel_size": 4, "expansion": 2, "bias": True}
    conv_model = CausalConv1dMixer(**conv_cfg)
    conv_actual_params = sum(p.numel() for p in conv_model.parameters())
    conv_est = local.get_estimator("mixer", "causal_conv")
    assert conv_est is not None
    conv_hint_bf16 = conv_est(conv_cfg, "bf16")
    assert conv_hint_bf16.state_bytes_per_token == 0.0
    assert conv_hint_bf16.param_count == float(conv_actual_params)
    assert conv_hint_bf16.fixed_state_bytes == float(64 * 3 * 2.0)

    conv_graph = _make_single_mixer_graph("causal_conv", conv_cfg, precision="bf16")
    err_8k, est_8k = validate_graph_with_estimate(
        conv_graph, _make_profile(8192), mode="decode", registry=local
    )
    err_16k, est_16k = validate_graph_with_estimate(
        conv_graph, _make_profile(16384), mode="decode", registry=local
    )
    assert err_8k == [] and err_16k == []
    assert est_8k is not None and est_16k is not None
    assert est_8k.state_mib == est_16k.state_mib
    assert est_8k.state_mib == pytest.approx((64 * 3 * 2.0) / MIB)

    attn_cfg = {
        "d_model": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "window_size": 128,
        "sink_tokens": 4,
        "bias": True,
    }
    attn_model = SlidingWindowAttention(**attn_cfg)
    attn_actual_params = sum(p.numel() for p in attn_model.parameters())
    attn_est = local.get_estimator("mixer", "sliding_attn")
    assert attn_est is not None
    attn_hint_fp32 = attn_est(attn_cfg, "fp32")
    assert attn_hint_fp32.state_bytes_per_token == 0.0
    assert attn_hint_fp32.param_count == float(attn_actual_params)
    expected_attn_fixed_fp32 = 2.0 * (4 + 128) * 2 * 8 * 4.0
    assert attn_hint_fp32.fixed_state_bytes == expected_attn_fixed_fp32

    attn_graph = _make_single_mixer_graph("sliding_attn", attn_cfg, precision="fp32")
    err_8k, est_8k = validate_graph_with_estimate(
        attn_graph, _make_profile(8192), mode="decode", registry=local
    )
    err_16k, est_16k = validate_graph_with_estimate(
        attn_graph, _make_profile(16384), mode="decode", registry=local
    )
    assert err_8k == [] and err_16k == []
    assert est_8k is not None and est_16k is not None
    assert est_8k.state_mib == est_16k.state_mib
    assert est_8k.state_mib == pytest.approx(expected_attn_fixed_fp32 / MIB)

    # Verify bias=False and kernel_size=1 exact param/state counts.
    conv_k1_cfg = {"d_model": 32, "kernel_size": 1, "expansion": 3, "bias": False}
    conv_k1_params = sum(p.numel() for p in CausalConv1dMixer(**conv_k1_cfg).parameters())
    conv_k1_hint = conv_est(conv_k1_cfg, "fp32")
    assert conv_k1_hint.param_count == float(conv_k1_params)
    assert conv_k1_hint.fixed_state_bytes == 0.0
    assert conv_k1_hint.state_bytes_per_token == 0.0

    attn_nb_cfg = {
        "d_model": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "window_size": 16,
        "sink_tokens": 0,
        "bias": False,
    }
    attn_nb_params = sum(p.numel() for p in SlidingWindowAttention(**attn_nb_cfg).parameters())
    attn_nb_hint = attn_est(attn_nb_cfg, "bf16")
    assert attn_nb_hint.param_count == float(attn_nb_params)
    assert attn_nb_hint.fixed_state_bytes == 2.0 * 16 * 2 * 8 * 2.0


def test_non_attn_mixers_registry_metadata_core_state_and_errors() -> None:
    local = PluginRegistry()
    register_builtin_plugins(local)
    register_builtin_plugins(local)

    conv_meta, _ = local.get("mixer", "causal_conv")
    assert conv_meta.state_scaling == "O(W)"
    assert conv_meta.kernel_reqs == ("causal_conv1d",)

    attn_meta, _ = local.get("mixer", "sliding_attn")
    assert attn_meta.state_scaling == "O(W)"
    assert attn_meta.kernel_reqs == ()

    # CoreState compatibility (memory_bytes, detach, slice_batch).
    conv = CausalConv1dMixer(d_model=16, kernel_size=4)
    attn = SlidingWindowAttention(d_model=16, n_heads=4, n_kv_heads=2, window_size=4, sink_tokens=2)
    x = torch.randn(3, 10, 16)
    _, c_state = conv(x, None, ExecContext(mode="decode", seq_len=10))
    _, a_state = attn(x, None, ExecContext(mode="decode", seq_len=10))
    cs = CoreState()
    cs.set_node_state("c", c_state)
    cs.set_node_state("a", a_state)
    assert cs.memory_bytes() > 0
    sliced = cs.slice_batch(slice(0, 2))
    assert sliced.node_state("c").shape[0] == 2
    assert sliced.node_state("a")[0].shape[0] == 2
    assert sliced.node_state("a")[2] == 10
    assert cs.detach().node_state("a")[0].requires_grad is False

    # Invalid causal=False rejected loudly.
    with pytest.raises(ValueError, match="causal"):
        conv(x, None, ExecContext(mode="eval", seq_len=10, causal=False))
    with pytest.raises(ValueError, match="causal"):
        attn(x, None, ExecContext(mode="eval", seq_len=10, causal=False))


def test_causal_conv_empty_seq_and_bad_state_shape() -> None:
    mixer = CausalConv1dMixer(d_model=32, kernel_size=4, expansion=2, bias=True)
    mixer.eval()
    x_empty = torch.randn(2, 0, 32)

    # train/eval with state=None returns (x, None) without running conv.
    out_train, st_train = mixer(x_empty, None, ExecContext(mode="train", seq_len=0, causal=True))
    assert out_train.shape == (2, 0, 32)
    assert st_train is None

    out_eval, st_eval = mixer(x_empty, None, ExecContext(mode="eval", seq_len=0, causal=True))
    assert out_eval.shape == (2, 0, 32)
    assert st_eval is None

    # decode with state=None returns a zero ring buffer of shape (B, inner_dim, kernel_size - 1).
    out_dec_init, st_dec_init = mixer(
        x_empty, None, ExecContext(mode="decode", seq_len=0, causal=True)
    )
    assert out_dec_init.shape == (2, 0, 32)
    assert st_dec_init is not None
    assert st_dec_init.shape == (2, 64, 3)
    assert st_dec_init.dtype == x_empty.dtype
    assert torch.count_nonzero(st_dec_init).item() == 0

    # decode with valid state preserves state unchanged without aliasing storage.
    init_state = torch.randn(2, 64, 3)
    out_dec, st_dec = mixer(x_empty, init_state, ExecContext(mode="decode", seq_len=0, causal=True))
    assert out_dec.shape == (2, 0, 32)
    assert st_dec is not None
    assert torch.equal(st_dec, init_state)
    assert st_dec.is_contiguous()
    assert st_dec.data_ptr() != init_state.data_ptr()

    # decode with invalid state shape raises ValueError.
    with pytest.raises(ValueError, match="state shape"):
        mixer(x_empty, torch.zeros(2, 64, 2), ExecContext(mode="decode", seq_len=0, causal=True))
    with pytest.raises(ValueError, match="state shape"):
        mixer(x_empty, torch.zeros(1, 64, 3), ExecContext(mode="decode", seq_len=0, causal=True))

    # kernel_size=1 returns None when state is None and rejects non-None state.
    mixer_k1 = CausalConv1dMixer(d_model=32, kernel_size=1, expansion=2, bias=False)
    out_k1, st_k1 = mixer_k1(x_empty, None, ExecContext(mode="decode", seq_len=0, causal=True))
    assert out_k1.shape == (2, 0, 32)
    assert st_k1 is None
    with pytest.raises(ValueError, match="kernel_size=1"):
        mixer_k1(x_empty, torch.zeros(2, 64, 0), ExecContext(mode="decode", seq_len=0, causal=True))


def test_gated_deltanet_full_vs_incremental_parity() -> None:
    torch.manual_seed(10)
    mixer = GatedDeltaNetMixer(d_model=64, n_heads=4, bias=False)
    mixer.eval()

    x = torch.randn(2, 16, 64)
    full_out, full_state = mixer(x, None, ExecContext(mode="eval", seq_len=16, causal=True))
    assert full_state is None
    assert full_out.shape == (2, 16, 64)

    out_prefill, state = mixer(x[:, :6], None, ExecContext(mode="decode", seq_len=6, causal=True))
    assert state is not None
    assert state.shape == (2, 4, 16, 16)
    assert state.dtype == torch.float32

    out_chunk, state = mixer(x[:, 6:10], state, ExecContext(mode="decode", seq_len=4, causal=True))
    assert state is not None
    assert state.shape == (2, 4, 16, 16)

    outputs = [out_prefill, out_chunk]
    step_ctx = ExecContext(mode="decode", seq_len=1, causal=True)
    for t in range(10, 16):
        out_t, state = mixer(x[:, t : t + 1], state, step_ctx)
        assert state is not None
        assert state.shape == (2, 4, 16, 16)
        outputs.append(out_t)

    inc_out = torch.cat(outputs, dim=1)
    assert torch.allclose(full_out, inc_out, atol=1e-4, rtol=1e-4)

    # bf16 input must still keep recurrent state in float32 and return input dtype.
    x_bf16 = x.to(torch.bfloat16)
    mixer_bf16 = GatedDeltaNetMixer(d_model=64, n_heads=4, bias=False).to(torch.bfloat16)
    mixer_bf16.eval()
    bf16_out, bf16_state = mixer_bf16(
        x_bf16[:, :4], None, ExecContext(mode="decode", seq_len=4, causal=True)
    )
    assert bf16_out.dtype == torch.bfloat16
    assert bf16_state is not None
    assert bf16_state.dtype == torch.float32
    assert bf16_state.shape == (2, 4, 16, 16)


def test_gated_deltanet_state_shape_is_constant_with_sequence_length() -> None:
    torch.manual_seed(11)
    mixer = GatedDeltaNetMixer(d_model=64, n_heads=4, bias=False)
    mixer.eval()

    x = torch.randn(2, 40, 64)
    _, state_5 = mixer(x[:, :5], None, ExecContext(mode="decode", seq_len=5, causal=True))
    _, state_40 = mixer(x, None, ExecContext(mode="decode", seq_len=40, causal=True))

    assert state_5 is not None and state_40 is not None
    assert state_5.shape == (2, 4, 16, 16)
    assert state_5.dtype == torch.float32
    assert state_40.shape == (2, 4, 16, 16)
    assert state_40.dtype == torch.float32


def test_gated_deltanet_backward_finite_grads_and_backend_label() -> None:
    torch.manual_seed(12)
    mixer = GatedDeltaNetMixer(d_model=64, n_heads=4, bias=True)
    assert mixer.backend == "torch-fallback"

    x = torch.randn(2, 12, 64, requires_grad=True)
    out, state = mixer(x, None, ExecContext(mode="train", seq_len=12, causal=True))
    assert state is None
    loss = out.pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad.abs().sum().item() > 0.0
    for proj_name in ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "o_proj"):
        proj = getattr(mixer, proj_name)
        for p_name, param in proj.named_parameters():
            assert param.grad is not None, f"Missing grad for {proj_name}.{p_name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {proj_name}.{p_name}"
            assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {proj_name}.{p_name}"

    with pytest.raises(ValueError, match="causal"):
        mixer(x.detach(), None, ExecContext(mode="eval", seq_len=12, causal=False))


def test_gated_deltanet_estimator_fixed_o1_state_and_exact_params() -> None:
    local = PluginRegistry()
    register_builtin_plugins(local)
    register_builtin_plugins(local)

    meta, _ = local.get("mixer", "gated_deltanet")
    assert meta.state_scaling == "O(1)"
    assert meta.kernel_reqs == ("flash-linear-attention",)

    cfg = {"d_model": 32, "n_heads": 4, "bias": False}
    model = GatedDeltaNetMixer(**cfg)
    actual_params = sum(p.numel() for p in model.parameters())
    est = local.get_estimator("mixer", "gated_deltanet")
    assert est is not None

    hint_bf16 = est(cfg, "bf16")
    hint_fp32 = est(cfg, "fp32")
    expected_fixed_state = float(4 * 8 * 8 * 4)
    assert hint_bf16.state_bytes_per_token == 0.0
    assert hint_bf16.fixed_state_bytes == expected_fixed_state
    assert hint_fp32.fixed_state_bytes == expected_fixed_state
    assert hint_bf16.param_count == float(actual_params)

    graph = _make_single_mixer_graph(
        "gated_deltanet", cfg, precision="bf16", max_seq_len=32768
    )
    err_8k, est_8k = validate_graph_with_estimate(
        graph, _make_profile(8192), mode="decode", registry=local
    )
    err_32k, est_32k = validate_graph_with_estimate(
        graph, _make_profile(32768), mode="decode", registry=local
    )
    assert err_8k == [] and err_32k == []
    assert est_8k is not None and est_32k is not None
    assert est_8k.state_mib == est_32k.state_mib
    assert est_8k.state_mib == pytest.approx(expected_fixed_state / MIB)

    # Verify explicit head_dim != d_model // n_heads and bias=True.
    cfg_custom = {"d_model": 32, "n_heads": 4, "head_dim": 12, "bias": True}
    custom_params = sum(p.numel() for p in GatedDeltaNetMixer(**cfg_custom).parameters())
    custom_hint = est(cfg_custom, "bf16")
    assert custom_hint.param_count == float(custom_params)
    assert custom_hint.fixed_state_bytes == float(4 * 12 * 12 * 4)
    assert custom_hint.state_bytes_per_token == 0.0

    # CoreState compatibility.
    x = torch.randn(3, 10, 32)
    _, d_state = model(x, None, ExecContext(mode="decode", seq_len=10))
    cs = CoreState()
    cs.set_node_state("gd", d_state)
    assert cs.memory_bytes() == int(3 * expected_fixed_state)
    assert cs.slice_batch(slice(0, 2)).node_state("gd").shape == (2, 4, 8, 8)
    assert cs.detach().node_state("gd").requires_grad is False


def _manual_fp32_deltanet_state(
    mixer: GatedDeltaNetMixer,
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    g_raw: torch.Tensor,
    b_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = q_raw.shape
    with torch.autocast(device_type=q_raw.device.type, enabled=False):
        q = F.normalize(
            q_raw.view(bsz, seq_len, mixer.n_heads, mixer.head_dim).float(),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        k = F.normalize(
            k_raw.view(bsz, seq_len, mixer.n_heads, mixer.head_dim).float(),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        v = v_raw.view(bsz, seq_len, mixer.n_heads, mixer.head_dim).float()
        alpha = torch.sigmoid(g_raw.float()).unsqueeze(-1).unsqueeze(-1)
        beta = torch.sigmoid(b_raw.float()).unsqueeze(-1).unsqueeze(-1)
        s = torch.zeros(
            bsz, mixer.n_heads, mixer.head_dim, mixer.head_dim, device=q.device, dtype=torch.float32
        )
        outs = []
        for t in range(seq_len):
            q_t, k_t, v_t = q[:, t], k[:, t], v[:, t]
            s = alpha[:, t] * s
            v_pred = (k_t.unsqueeze(-2) @ s).squeeze(-2)
            s = s + beta[:, t] * torch.einsum("bhk,bhv->bhkv", k_t, v_t - v_pred)
            outs.append((q_t.unsqueeze(-2) @ s).squeeze(-2))
        y = torch.stack(outs, dim=1).reshape(bsz, seq_len, mixer.inner_dim)
    return y, s


def _check_autocast_fp32_recurrence(device: str) -> None:
    torch.manual_seed(21)
    mixer = GatedDeltaNetMixer(d_model=64, n_heads=4, bias=False).to(device)
    mixer.eval()
    x = torch.randn(2, 32, 64, device=device, dtype=torch.float32)

    captured: dict[str, torch.Tensor] = {}
    hooks = [
        getattr(mixer, name).register_forward_hook(
            lambda _m, _inp, out, key=name: captured.__setitem__(key, out)
        )
        for name in ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj")
    ]
    try:
        with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
            out, state = mixer(x, None, ExecContext(mode="decode", seq_len=32, causal=True))
    finally:
        for h in hooks:
            h.remove()

    assert out.dtype == x.dtype
    assert state is not None and state.dtype == torch.float32

    _ref_y, ref_state = _manual_fp32_deltanet_state(
        mixer,
        captured["q_proj"],
        captured["k_proj"],
        captured["v_proj"],
        captured["g_proj"],
        captured["b_proj"],
    )
    assert torch.allclose(state, ref_state, atol=1e-6, rtol=1e-6)


def test_gated_deltanet_autocast_keeps_recurrence_fp32_cpu() -> None:
    _check_autocast_fp32_recurrence("cpu")


@pytest.mark.gpu
def test_gated_deltanet_autocast_keeps_recurrence_fp32_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    _check_autocast_fp32_recurrence("cuda")


def test_gated_deltanet_empty_seq_and_bad_state_shape() -> None:
    torch.manual_seed(22)
    mixer = GatedDeltaNetMixer(d_model=32, n_heads=4, bias=False)
    mixer.eval()

    x_empty = torch.randn(2, 0, 32)
    out_eval, st_eval = mixer(x_empty, None, ExecContext(mode="eval", seq_len=0, causal=True))
    assert out_eval.shape == (2, 0, 32)
    assert st_eval is None

    init_state = torch.randn(2, 4, 8, 8, dtype=torch.float32)
    out_dec, st_dec = mixer(x_empty, init_state, ExecContext(mode="decode", seq_len=0, causal=True))
    assert out_dec.shape == (2, 0, 32)
    assert st_dec is not None and st_dec.dtype == torch.float32
    assert torch.equal(st_dec, init_state)

    x = torch.randn(2, 4, 32)
    with pytest.raises(ValueError, match="state shape"):
        mixer(x, torch.zeros(2, 4, 4, 4), ExecContext(mode="decode", seq_len=4, causal=True))
    with pytest.raises(ValueError, match="state shape"):
        mixer(x, torch.zeros(1, 4, 8, 8), ExecContext(mode="decode", seq_len=4, causal=True))
