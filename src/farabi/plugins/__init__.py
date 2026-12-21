"""Baseline dual-mode Transformer plugins and idempotent registry setup."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from farabi.core.contracts import PluginMeta
from farabi.core.registry import REGISTRY, PluginRegistry
from farabi.plugins.channels.mlp import DenseMLP
from farabi.plugins.depth.sequential import SequentialSchedule
from farabi.plugins.encoders.byte import ByteEncoder
from farabi.plugins.mixers.softmax_attn import SoftmaxAttention
from farabi.plugins.readouts.lm_head import LMHead

_BUILTIN_PLUGINS: tuple[tuple[PluginMeta, Callable[..., Any]], ...] = (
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
    ),
)


def register_builtin_plugins(registry: PluginRegistry = REGISTRY) -> PluginRegistry:
    """Register all built-in baseline plugins idempotently on ``registry``."""
    for meta, factory in _BUILTIN_PLUGINS:
        try:
            registry.get(meta.kind, meta.name)
        except KeyError:
            registry.register(meta, factory)
    return registry


__all__ = [
    "ByteEncoder",
    "DenseMLP",
    "LMHead",
    "SequentialSchedule",
    "SoftmaxAttention",
    "register_builtin_plugins",
]
