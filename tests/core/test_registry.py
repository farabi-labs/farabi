"""Tests for PluginMeta, PluginRegistry, and dual-mode contracts."""

from __future__ import annotations

import json

import pytest

from farabi.core.contracts import (
    ChannelMixer,
    DepthSchedule,
    Encoder,
    ExecContext,
    MemoryModule,
    PluginMeta,
    Readout,
    SequenceMixer,
)
from farabi.core.registry import REGISTRY, PluginRegistry


def test_registry_register_duplicate_fails_and_describe_is_json_safe() -> None:
    reg = PluginRegistry()
    meta_attn = PluginMeta(
        name="softmax_attn",
        kind="sequence_mixer",
        version="0.1.0",
        state_scaling="O(T)",
        supported_precisions=("fp32", "bf16"),
        kernel_reqs=(),
        capabilities=("causal", "kv_cache"),
    )
    meta_rec = PluginMeta(
        name="gated_delta",
        kind="sequence_mixer",
        version="0.1.0",
        state_scaling="O(1)",
        supported_precisions=("fp32", "bf16"),
        kernel_reqs=("fla",),
    )

    def _factory_a() -> str:
        return "a"

    def _factory_b() -> str:
        return "b"

    reg.register(meta_attn, _factory_a)
    reg.register(meta_rec, _factory_b)

    with pytest.raises(ValueError, match="already registered"):
        reg.register(meta_attn, _factory_b)

    got_meta, got_factory = reg.get("sequence_mixer", "softmax_attn")
    assert got_meta == meta_attn
    assert got_factory is _factory_a

    with pytest.raises(KeyError):
        reg.get("sequence_mixer", "nonexistent")

    described = reg.describe()
    encoded = json.dumps(described)
    decoded = json.loads(encoded)
    assert len(decoded) == 2

    by_name = {entry["name"]: entry for entry in decoded}
    assert by_name["softmax_attn"]["state_scaling"] == "O(T)"
    assert by_name["softmax_attn"]["supported_precisions"] == ["fp32", "bf16"]
    assert by_name["gated_delta"]["state_scaling"] == "O(1)"
    assert by_name["gated_delta"]["kernel_reqs"] == ["fla"]

    assert reg.describe(kind="channel_mixer") == []
    assert len(reg.describe(kind="sequence_mixer")) == 2
    assert isinstance(REGISTRY, PluginRegistry)


def test_exec_context_and_protocols_exist() -> None:
    ctx = ExecContext(mode="decode", seq_len=1)
    assert ctx.causal is True
    assert ctx.logits_to_keep is None

    for proto in (Encoder, SequenceMixer, ChannelMixer, DepthSchedule, MemoryModule, Readout):
        assert hasattr(proto, "forward")
