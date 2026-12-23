"""Baseline dual-mode Transformer plugins and idempotent registry setup."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any

from farabi.core.contracts import PluginMeta
from farabi.core.registry import REGISTRY, NodeMemoryEstimator, NodeMemoryHint, PluginRegistry
from farabi.plugins.channels.mlp import DenseMLP
from farabi.plugins.channels.moe_routed import MoERoutedMLP
from farabi.plugins.channels.rms_swiglu import RMSSwiGLUMLP
from farabi.plugins.channels.sparse_topk import SparseTopKMLP
from farabi.plugins.depth.adaptive_halt import AdaptiveHaltSchedule
from farabi.plugins.depth.damped_loop import DampedLoopSchedule
from farabi.plugins.depth.sequential import SequentialSchedule
from farabi.plugins.encoders.byte import ByteEncoder
from farabi.plugins.encoders.token_embed import TokenEmbedEncoder
from farabi.plugins.memory.slot_memory import SlotWorkingMemory
from farabi.plugins.mixers.causal_conv import CausalConv1dMixer
from farabi.plugins.mixers.gated_deltanet import GatedDeltaNetMixer
from farabi.plugins.mixers.rope_attn import RoPEAttention
from farabi.plugins.mixers.sliding_attn import SlidingWindowAttention
from farabi.plugins.mixers.softmax_attn import SoftmaxAttention
from farabi.plugins.norms import RMSNorm
from farabi.plugins.readouts.halt_head import HaltUncertaintyReadout
from farabi.plugins.readouts.lm_head import LMHead
from farabi.plugins.readouts.rms_lm_head import RMSLMHead
from farabi.profiles import BYTES_PER_PARAM


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _estimate_token_embed(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    vocab_size = cfg.get("vocab_size")
    d_model = cfg.get("d_model")
    if not (_is_positive_int(vocab_size) and _is_positive_int(d_model)):
        raise ValueError(
            f"invalid encoder/token_embed config for estimation: "
            f"vocab_size={vocab_size!r}, d_model={d_model!r}"
        )
    return NodeMemoryHint(param_count=float(vocab_size * d_model), state_bytes_per_token=0.0)


def _estimate_rope_attn(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    d_model = cfg.get("d_model")
    n_heads = cfg.get("n_heads")
    n_kv_heads = cfg.get("n_kv_heads")
    kv_heads = n_heads if n_kv_heads is None else n_kv_heads
    head_dim = cfg.get("head_dim")
    qkv_bias = bool(cfg.get("qkv_bias", False))
    o_bias = bool(cfg.get("o_bias", False))
    rope_theta = cfg.get("rope_theta", 10000.0)
    rms_norm_eps = cfg.get("rms_norm_eps", 1e-6)
    if not (_is_positive_int(d_model) and _is_positive_int(n_heads) and _is_positive_int(kv_heads)):
        raise ValueError(
            f"invalid mixer/rope_attn config for estimation: "
            f"d_model={d_model!r}, n_heads={n_heads!r}, n_kv_heads={kv_heads!r}"
        )
    if n_heads % kv_heads != 0:
        raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={kv_heads}")
    if head_dim is None:
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        resolved_head_dim = d_model // n_heads
    else:
        if not _is_positive_int(head_dim):
            raise ValueError(
                f"invalid mixer/rope_attn config for estimation: head_dim={head_dim!r}"
            )
        resolved_head_dim = head_dim
    if resolved_head_dim % 2 != 0:
        raise ValueError(
            f"head_dim must be even for rotate_half RoPE, got {resolved_head_dim}"
        )
    if not _is_finite_number(rope_theta) or float(rope_theta) <= 0.0:
        raise ValueError(
            f"invalid mixer/rope_attn config for estimation: rope_theta={rope_theta!r}"
        )
    if not _is_finite_number(rms_norm_eps) or float(rms_norm_eps) <= 0.0:
        raise ValueError(
            f"invalid mixer/rope_attn config for estimation: rms_norm_eps={rms_norm_eps!r}"
        )
    q_out = n_heads * resolved_head_dim
    kv_out = kv_heads * resolved_head_dim
    params = d_model + d_model * q_out + 2 * d_model * kv_out + q_out * d_model
    if qkv_bias:
        params += q_out + 2 * kv_out
    if o_bias:
        params += d_model
    prec = precision.strip() if isinstance(precision, str) else ""
    elem_bytes = BYTES_PER_PARAM.get(prec, 0.0)
    state_bpt = 2.0 * kv_heads * resolved_head_dim * elem_bytes
    return NodeMemoryHint(param_count=float(params), state_bytes_per_token=state_bpt)


def _estimate_rms_swiglu(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    d_model = cfg.get("d_model")
    intermediate_size = cfg.get("intermediate_size")
    rms_norm_eps = cfg.get("rms_norm_eps", 1e-6)
    if not (_is_positive_int(d_model) and _is_positive_int(intermediate_size)):
        raise ValueError(
            f"invalid channel/rms_swiglu config for estimation: "
            f"d_model={d_model!r}, intermediate_size={intermediate_size!r}"
        )
    if not _is_finite_number(rms_norm_eps) or float(rms_norm_eps) <= 0.0:
        raise ValueError(
            f"invalid channel/rms_swiglu config for estimation: rms_norm_eps={rms_norm_eps!r}"
        )
    params = d_model + 3 * d_model * intermediate_size
    return NodeMemoryHint(param_count=float(params), state_bytes_per_token=0.0)


def _estimate_rms_lm_head(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    d_model = cfg.get("d_model")
    vocab_size = cfg.get("vocab_size")
    rms_norm_eps = cfg.get("rms_norm_eps", 1e-6)
    if not (_is_positive_int(d_model) and _is_positive_int(vocab_size)):
        raise ValueError(
            f"invalid readout/rms_lm_head config for estimation: "
            f"d_model={d_model!r}, vocab_size={vocab_size!r}"
        )
    if not _is_finite_number(rms_norm_eps) or float(rms_norm_eps) <= 0.0:
        raise ValueError(
            f"invalid readout/rms_lm_head config for estimation: rms_norm_eps={rms_norm_eps!r}"
        )
    tied_from = cfg.get("tied_from")
    if isinstance(tied_from, str) and tied_from.strip():
        params = d_model
    else:
        params = d_model + vocab_size * d_model
    return NodeMemoryHint(param_count=float(params), state_bytes_per_token=0.0)


def _estimate_byte(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    vocab_size = cfg.get("vocab_size", 256)
    d_model = cfg.get("d_model", 256)
    max_seq_len = cfg.get("max_seq_len", 8192)
    if not (
        _is_positive_int(vocab_size)
        and _is_positive_int(d_model)
        and _is_positive_int(max_seq_len)
    ):
        raise ValueError(
            f"invalid encoder/byte config for estimation: "
            f"vocab_size={vocab_size!r}, d_model={d_model!r}, max_seq_len={max_seq_len!r}"
        )
    # Include the non-persistent sinusoidal pe buffer moved to CUDA at node precision.
    return NodeMemoryHint(param_count=float(vocab_size * d_model + max_seq_len * d_model))


def _estimate_softmax_attn(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    d_model = cfg.get("d_model")
    n_heads = cfg.get("n_heads")
    n_kv_heads = cfg.get("n_kv_heads")
    kv_heads = n_heads if n_kv_heads is None else n_kv_heads
    bias = bool(cfg.get("bias", False))
    if not (_is_positive_int(d_model) and _is_positive_int(n_heads) and _is_positive_int(kv_heads)):
        raise ValueError(
            f"invalid mixer/softmax_attn config for estimation: "
            f"d_model={d_model!r}, n_heads={n_heads!r}, n_kv_heads={kv_heads!r}"
        )
    if d_model % n_heads != 0:
        raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
    if n_heads % kv_heads != 0:
        raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={kv_heads}")
    head_dim = d_model // n_heads
    q_out = n_heads * head_dim
    kv_out = kv_heads * head_dim
    params = 2 * d_model + d_model * q_out + 2 * d_model * kv_out + q_out * d_model
    if bias:
        params += q_out + 2 * kv_out + d_model
    prec = precision.strip() if isinstance(precision, str) else ""
    elem_bytes = BYTES_PER_PARAM.get(prec, 0.0)
    state_bpt = 2.0 * kv_heads * head_dim * elem_bytes
    return NodeMemoryHint(param_count=float(params), state_bytes_per_token=state_bpt)


def _estimate_causal_conv(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    d_model = cfg.get("d_model")
    kernel_size = cfg.get("kernel_size", 4)
    expansion = cfg.get("expansion", 2)
    bias = bool(cfg.get("bias", True))
    if not (
        _is_positive_int(d_model)
        and _is_positive_int(kernel_size)
        and _is_positive_int(expansion)
    ):
        raise ValueError(
            f"invalid mixer/causal_conv config for estimation: "
            f"d_model={d_model!r}, kernel_size={kernel_size!r}, expansion={expansion!r}"
        )
    inner_dim = d_model * expansion
    params = 2 * d_model + 3 * d_model * inner_dim + inner_dim * kernel_size
    if bias:
        params += 3 * inner_dim + d_model
    prec = precision.strip() if isinstance(precision, str) else ""
    elem_bytes = BYTES_PER_PARAM.get(prec, 0.0)
    fixed_state_bytes = float(inner_dim * (kernel_size - 1) * elem_bytes)
    return NodeMemoryHint(
        param_count=float(params),
        state_bytes_per_token=0.0,
        fixed_state_bytes=fixed_state_bytes,
    )


def _estimate_gated_deltanet(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    d_model = cfg.get("d_model")
    n_heads = cfg.get("n_heads", 4)
    head_dim = cfg.get("head_dim")
    bias = bool(cfg.get("bias", False))
    if not (_is_positive_int(d_model) and _is_positive_int(n_heads)):
        raise ValueError(
            f"invalid mixer/gated_deltanet config for estimation: "
            f"d_model={d_model!r}, n_heads={n_heads!r}, head_dim={head_dim!r}"
        )
    if head_dim is None:
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        resolved_head_dim = d_model // n_heads
    else:
        if not _is_positive_int(head_dim):
            raise ValueError(
                f"invalid mixer/gated_deltanet config for estimation: head_dim={head_dim!r}"
            )
        resolved_head_dim = head_dim
    inner_dim = n_heads * resolved_head_dim
    params = 2 * d_model + 4 * d_model * inner_dim + 2 * d_model * n_heads
    if bias:
        params += 3 * inner_dim + 2 * n_heads + d_model
    # Recurrent state matrix S is held strictly in float32 (4 bytes/elem).
    fixed_state_bytes = float(n_heads * resolved_head_dim * resolved_head_dim * 4)
    return NodeMemoryHint(
        param_count=float(params),
        state_bytes_per_token=0.0,
        fixed_state_bytes=fixed_state_bytes,
    )


def _estimate_sliding_attn(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    d_model = cfg.get("d_model")
    n_heads = cfg.get("n_heads")
    n_kv_heads = cfg.get("n_kv_heads")
    kv_heads = n_heads if n_kv_heads is None else n_kv_heads
    window_size = cfg.get("window_size", 128)
    sink_tokens = cfg.get("sink_tokens", 4)
    bias = bool(cfg.get("bias", True))
    if not (
        _is_positive_int(d_model)
        and _is_positive_int(n_heads)
        and _is_positive_int(kv_heads)
        and _is_positive_int(window_size)
        and _is_non_negative_int(sink_tokens)
    ):
        raise ValueError(
            f"invalid mixer/sliding_attn config for estimation: "
            f"d_model={d_model!r}, n_heads={n_heads!r}, n_kv_heads={kv_heads!r}, "
            f"window_size={window_size!r}, sink_tokens={sink_tokens!r}"
        )
    if d_model % n_heads != 0:
        raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
    if n_heads % kv_heads != 0:
        raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={kv_heads}")
    head_dim = d_model // n_heads
    q_out = n_heads * head_dim
    kv_out = kv_heads * head_dim
    params = 2 * d_model + d_model * q_out + 2 * d_model * kv_out + q_out * d_model
    if bias:
        params += q_out + 2 * kv_out + d_model
    prec = precision.strip() if isinstance(precision, str) else ""
    elem_bytes = BYTES_PER_PARAM.get(prec, 0.0)
    fixed_state_bytes = 2.0 * (sink_tokens + window_size) * kv_heads * head_dim * elem_bytes
    return NodeMemoryHint(
        param_count=float(params),
        state_bytes_per_token=0.0,
        fixed_state_bytes=fixed_state_bytes,
    )


def _estimate_mlp(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    d_model = cfg.get("d_model")
    expansion = cfg.get("expansion", 4)
    activation = cfg.get("activation", "gelu")
    if not (
        _is_positive_int(d_model)
        and _is_positive_int(expansion)
        and activation in ("gelu", "swiglu")
    ):
        raise ValueError(
            f"invalid channel/mlp config for estimation: "
            f"d_model={d_model!r}, expansion={expansion!r}, activation={activation!r}"
        )
    hidden_dim = d_model * expansion
    if activation == "gelu":
        params = 2 * d_model + d_model * hidden_dim + hidden_dim + hidden_dim * d_model + d_model
    else:
        params = 2 * d_model + 3 * d_model * hidden_dim
    return NodeMemoryHint(param_count=float(params))


def _estimate_sparse_topk(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    d_model = cfg.get("d_model")
    expansion = cfg.get("expansion", 4)
    active_fraction = cfg.get("active_fraction", 0.25)
    if not (
        _is_positive_int(d_model)
        and _is_positive_int(expansion)
        and not isinstance(active_fraction, bool)
        and isinstance(active_fraction, (int, float))
        and math.isfinite(active_fraction)
        and 0.0 < float(active_fraction) <= 1.0
    ):
        raise ValueError(
            f"invalid channel/sparse_topk config for estimation: "
            f"d_model={d_model!r}, expansion={expansion!r}, active_fraction={active_fraction!r}"
        )
    hidden_dim = d_model * expansion
    params = 2 * d_model + d_model * hidden_dim + hidden_dim + hidden_dim * d_model + d_model
    return NodeMemoryHint(
        param_count=float(params),
        state_bytes_per_token=0.0,
        fixed_state_bytes=0.0,
    )


def _estimate_moe_routed(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    d_model = cfg.get("d_model")
    n_experts = cfg.get("n_experts", 4)
    top_k = cfg.get("top_k", 2)
    expert_expansion = cfg.get("expert_expansion", 2)
    activation = cfg.get("activation", "swiglu")
    if not (
        _is_positive_int(d_model)
        and _is_positive_int(n_experts)
        and _is_positive_int(top_k)
        and top_k <= n_experts
        and _is_positive_int(expert_expansion)
        and activation in ("gelu", "swiglu")
    ):
        raise ValueError(
            f"invalid channel/moe_routed config for estimation: "
            f"d_model={d_model!r}, n_experts={n_experts!r}, top_k={top_k!r}, "
            f"expert_expansion={expert_expansion!r}, activation={activation!r}"
        )
    hidden_dim = d_model * expert_expansion
    if activation == "gelu":
        per_expert = d_model * hidden_dim + hidden_dim + hidden_dim * d_model + d_model
    else:
        per_expert = 3 * d_model * hidden_dim
    # Always count ALL n_experts weights, never only active top_k.
    params = 2 * d_model + d_model * n_experts + n_experts * per_expert
    return NodeMemoryHint(
        param_count=float(params),
        state_bytes_per_token=0.0,
        fixed_state_bytes=0.0,
    )


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _estimate_damped_loop(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    loops = cfg.get("loops", 2)
    damping = cfg.get("damping", 0.5)
    cache_policy = cfg.get("cache_policy", "per_loop")
    if not _is_positive_int(loops):
        raise ValueError(
            f"invalid depth/damped_loop config for estimation: loops={loops!r}"
        )
    if not _is_finite_number(damping) or not (0.0 <= float(damping) <= 1.0):
        raise ValueError(
            f"invalid depth/damped_loop config for estimation: damping={damping!r}"
        )
    if cache_policy not in ("first", "last", "per_loop"):
        raise ValueError(
            f"invalid depth/damped_loop config for estimation: cache_policy={cache_policy!r}"
        )
    return NodeMemoryHint(param_count=0.0)


def _estimate_adaptive_halt(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    d_model = cfg.get("d_model")
    max_loops = cfg.get("max_loops", 4)
    halt_threshold = cfg.get("halt_threshold", 0.5)
    ponder_weight = cfg.get("ponder_weight", 0.01)
    if not _is_positive_int(d_model):
        raise ValueError(
            f"invalid depth/adaptive_halt config for estimation: d_model={d_model!r}"
        )
    if not _is_positive_int(max_loops):
        raise ValueError(
            f"invalid depth/adaptive_halt config for estimation: max_loops={max_loops!r}"
        )
    if not _is_finite_number(halt_threshold) or not (0.0 < float(halt_threshold) <= 1.0):
        raise ValueError(
            f"invalid depth/adaptive_halt config for estimation: halt_threshold={halt_threshold!r}"
        )
    if not _is_finite_number(ponder_weight) or float(ponder_weight) < 0.0:
        raise ValueError(
            f"invalid depth/adaptive_halt config for estimation: ponder_weight={ponder_weight!r}"
        )
    # Linear(d_model, 1) with bias.
    return NodeMemoryHint(param_count=float(d_model + 1))


def _estimate_halt_head(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    d_model = cfg.get("d_model")
    if not _is_positive_int(d_model):
        raise ValueError(
            f"invalid readout/halt_head config for estimation: d_model={d_model!r}"
        )
    # LayerNorm(d_model) (2*d_model) + Linear(d_model, 1) (d_model + 1).
    return NodeMemoryHint(param_count=float(3 * d_model + 1))


def _estimate_slot_working_memory(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    d_model = cfg.get("d_model")
    n_slots = cfg.get("n_slots", 16)
    n_heads = cfg.get("n_heads", 4)
    bias = bool(cfg.get("bias", False))
    if not (
        _is_positive_int(d_model) and _is_positive_int(n_slots) and _is_positive_int(n_heads)
    ):
        raise ValueError(
            f"invalid memory/slot_working_memory config for estimation: "
            f"d_model={d_model!r}, n_slots={n_slots!r}, n_heads={n_heads!r}"
        )
    if d_model % n_heads != 0:
        raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
    params = n_slots * d_model + 4 * d_model + 9 * d_model * d_model
    if bias:
        params += 8 * d_model
    prec = precision.strip() if isinstance(precision, str) else ""
    elem_bytes = BYTES_PER_PARAM.get(prec, 0.0)
    fixed_state_bytes = float(n_slots * d_model * elem_bytes)
    return NodeMemoryHint(
        param_count=float(params),
        state_bytes_per_token=0.0,
        fixed_state_bytes=fixed_state_bytes,
    )


def _estimate_lm_head(cfg: Mapping[str, Any], precision: str) -> NodeMemoryHint:
    del precision
    d_model = cfg.get("d_model")
    vocab_size = cfg.get("vocab_size")
    if not (_is_positive_int(d_model) and _is_positive_int(vocab_size)):
        raise ValueError(
            f"invalid readout/lm_head config for estimation: "
            f"d_model={d_model!r}, vocab_size={vocab_size!r}"
        )
    tied_from = cfg.get("tied_from")
    if isinstance(tied_from, str) and tied_from.strip():
        params = 2 * d_model
    else:
        params = 2 * d_model + vocab_size * d_model
    return NodeMemoryHint(param_count=float(params))


_BUILTIN_PLUGINS: tuple[tuple[PluginMeta, Callable[..., Any], NodeMemoryEstimator | None], ...] = (
    (
        PluginMeta(
            name="token_embed",
            kind="encoder",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("token_embed", "rope_ready"),
        ),
        TokenEmbedEncoder,
        _estimate_token_embed,
    ),
    (
        PluginMeta(
            name="rope_attn",
            kind="mixer",
            version="0.1.0",
            state_scaling="O(T)",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("causal", "gqa", "rope", "rmsnorm", "kv_cache"),
        ),
        RoPEAttention,
        _estimate_rope_attn,
    ),
    (
        PluginMeta(
            name="rms_swiglu",
            kind="channel",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("swiglu", "rmsnorm", "residual"),
        ),
        RMSSwiGLUMLP,
        _estimate_rms_swiglu,
    ),
    (
        PluginMeta(
            name="rms_lm_head",
            kind="readout",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("logits", "logits_to_keep", "tied_weight", "rmsnorm"),
        ),
        RMSLMHead,
        _estimate_rms_lm_head,
    ),
    (
        PluginMeta(
            name="byte",
            kind="encoder",
            version="0.1.0",
            state_scaling="O(1)",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("sinusoidal_pos", "incremental_step"),
        ),
        ByteEncoder,
        _estimate_byte,
    ),
    (
        PluginMeta(
            name="softmax_attn",
            kind="mixer",
            version="0.1.0",
            state_scaling="O(T)",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("causal", "gqa", "kv_cache"),
        ),
        SoftmaxAttention,
        _estimate_softmax_attn,
    ),
    (
        PluginMeta(
            name="causal_conv",
            kind="mixer",
            version="0.1.0",
            state_scaling="O(W)",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=("causal_conv1d",),
            capabilities=("causal", "depthwise_conv", "ring_buffer", "gated"),
        ),
        CausalConv1dMixer,
        _estimate_causal_conv,
    ),
    (
        PluginMeta(
            name="gated_deltanet",
            kind="mixer",
            version="0.1.0",
            state_scaling="O(1)",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=("flash-linear-attention",),
            capabilities=("causal", "recurrent", "delta_rule", "fp32_state"),
        ),
        GatedDeltaNetMixer,
        _estimate_gated_deltanet,
    ),
    (
        PluginMeta(
            name="sliding_attn",
            kind="mixer",
            version="0.1.0",
            state_scaling="O(W)",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("causal", "gqa", "sliding_window", "sink_tokens"),
        ),
        SlidingWindowAttention,
        _estimate_sliding_attn,
    ),
    (
        PluginMeta(
            name="mlp",
            kind="channel",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("gelu", "swiglu", "residual"),
        ),
        DenseMLP,
        _estimate_mlp,
    ),
    (
        PluginMeta(
            name="sparse_topk",
            kind="channel",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("relu", "topk_sparse", "residual"),
        ),
        SparseTopKMLP,
        _estimate_sparse_topk,
    ),
    (
        PluginMeta(
            name="moe_routed",
            kind="channel",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=(
                "moe",
                "topk_routing",
                "load_balance_aux_loss",
                "gelu",
                "swiglu",
                "residual",
            ),
        ),
        MoERoutedMLP,
        _estimate_moe_routed,
    ),
    (
        PluginMeta(
            name="sequential",
            kind="depth",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("sequential", "per_node_state"),
        ),
        SequentialSchedule,
        None,
    ),
    (
        PluginMeta(
            name="damped_loop",
            kind="depth",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=(
                "loop",
                "damped_update",
                "cache_policy_first",
                "cache_policy_last",
                "cache_policy_per_loop",
            ),
        ),
        DampedLoopSchedule,
        _estimate_damped_loop,
    ),
    (
        PluginMeta(
            name="adaptive_halt",
            kind="depth",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=(
                "loop",
                "adaptive_halt",
                "ponder_aux_loss",
                "per_token_halt_freeze",
                "chunk_invariant_decode",
                "per_loop_state",
            ),
        ),
        AdaptiveHaltSchedule,
        _estimate_adaptive_halt,
    ),
    (
        PluginMeta(
            name="slot_working_memory",
            kind="memory",
            version="0.1.0",
            state_scaling="O(1)",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("external_memory", "slot_bank", "causal", "read_write_gate"),
        ),
        SlotWorkingMemory,
        _estimate_slot_working_memory,
    ),
    (
        PluginMeta(
            name="lm_head",
            kind="readout",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("logits", "logits_to_keep", "tied_weight"),
        ),
        LMHead,
        _estimate_lm_head,
    ),
    (
        PluginMeta(
            name="halt_head",
            kind="readout",
            version="0.1.0",
            state_scaling="none",
            supported_precisions=("fp32", "bf16"),
            kernel_reqs=(),
            capabilities=("halt_logits", "halt_prob", "uncertainty"),
        ),
        HaltUncertaintyReadout,
        _estimate_halt_head,
    ),
)


def register_builtin_plugins(registry: PluginRegistry = REGISTRY) -> PluginRegistry:
    """Register all built-in baseline plugins idempotently on ``registry``."""
    for meta, factory, estimator in _BUILTIN_PLUGINS:
        try:
            registry.get(meta.kind, meta.name)
        except KeyError:
            registry.register(meta, factory, estimator=estimator)
    return registry


__all__ = [
    "AdaptiveHaltSchedule",
    "ByteEncoder",
    "CausalConv1dMixer",
    "DampedLoopSchedule",
    "DenseMLP",
    "GatedDeltaNetMixer",
    "HaltUncertaintyReadout",
    "LMHead",
    "MoERoutedMLP",
    "RMSLMHead",
    "RMSNorm",
    "RMSSwiGLUMLP",
    "RoPEAttention",
    "SequentialSchedule",
    "SlidingWindowAttention",
    "SlotWorkingMemory",
    "SoftmaxAttention",
    "SparseTopKMLP",
    "TokenEmbedEncoder",
    "register_builtin_plugins",
]
