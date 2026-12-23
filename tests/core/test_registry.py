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
from farabi.core.registry import REGISTRY, NodeMemoryHint, PluginRegistry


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


def test_registry_stores_plugin_estimator_and_keeps_describe_json_safe() -> None:
    reg = PluginRegistry()
    meta = PluginMeta(
        name="custom_ssm",
        kind="mixer",
        version="0.1.0",
        state_scaling="O(1)",
        supported_precisions=("fp32", "bf16"),
    )

    def _factory() -> str:
        return "ssm"

    def _estimator(cfg: dict, precision: str) -> NodeMemoryHint:
        del cfg, precision
        return NodeMemoryHint(param_count=1024, fixed_state_bytes=4096)

    reg.register(meta, _factory, estimator=_estimator)

    got_est = reg.get_estimator("mixer", "custom_ssm")
    assert got_est is _estimator
    hint = got_est({}, "bf16")
    assert hint == NodeMemoryHint(param_count=1024, state_bytes_per_token=0.0, fixed_state_bytes=4096)
    assert reg.get_estimator("mixer", "missing") is None

    encoded = json.dumps(reg.describe())
    decoded = json.loads(encoded)
    assert len(decoded) == 1
    assert decoded[0]["name"] == "custom_ssm"


@pytest.mark.parametrize(
    "field_name",
    ["param_count", "state_bytes_per_token", "fixed_state_bytes"],
)
@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf"), -1, -5000.0, 10**400, True, False],
)
def test_node_memory_hint_rejects_invalid_values(field_name: str, bad_value: object) -> None:
    kwargs: dict[str, object] = {"param_count": 0.0}
    kwargs[field_name] = bad_value
    with pytest.raises(ValueError, match=field_name):
        NodeMemoryHint(**kwargs)  # type: ignore[arg-type]


def test_node_memory_hint_accepts_zero_and_positive_numbers() -> None:
    assert NodeMemoryHint(param_count=0, state_bytes_per_token=0, fixed_state_bytes=0) == NodeMemoryHint(
        param_count=0.0, state_bytes_per_token=0.0, fixed_state_bytes=0.0
    )
    hint = NodeMemoryHint(param_count=1024, state_bytes_per_token=16.5, fixed_state_bytes=4096.0)
    assert hint.param_count == 1024
    assert hint.state_bytes_per_token == 16.5
    assert hint.fixed_state_bytes == 4096.0
