"""Tests for the graph-agnostic local agent loop and HF-free GraphGenerator."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest
import torch

from farabi.agent import AgentConfig, AgentRunResult, GraphGenerator, run_agent
from farabi.core.contracts import ExecContext
from farabi.core.events import EVENT_SCHEMA_VERSION
from farabi.core.graph import GraphSpec, NodeSpec, build_model
from farabi.core.state import CoreState
from farabi.eval.ml_workflow import MLSandbox
from farabi.eval.types import GenResult
from farabi.models.fake import FakeGenerator
from farabi.plugins import register_builtin_plugins
from farabi.profiles import HardwareProfile

_CPU_PROFILE = HardwareProfile(
    id="tiny-agent-cpu",
    vram_total_mib=8192,
    torch_usable_mib=7500,
    idle_context_mib=0,
    vram_budget_mib=7500,
    ram_gb=16.0,
    target_context=64,
    allow_cpu_offload=True,
    num_gpus=1,
    measured=False,
)


def _make_tiny_modular_model():
    register_builtin_plugins()
    torch.manual_seed(7)
    spec = GraphSpec(
        schema_version=1,
        id="tiny-agent-model",
        description="Tiny modular model for GraphGenerator tests",
        license="apache-2.0",
        origin="scratch",
        target_profile=_CPU_PROFILE.id,
        encoder=NodeSpec(
            plugin="token_embed",
            kind="encoder",
            config={"vocab_size": 256, "d_model": 32},
            precision="fp32",
            placement="cpu",
        ),
        nodes={
            "attn_0": NodeSpec(
                plugin="rope_attn",
                kind="mixer",
                config={
                    "d_model": 32,
                    "n_heads": 4,
                    "n_kv_heads": 2,
                    "qkv_bias": True,
                    "o_bias": False,
                    "rope_theta": 10000.0,
                    "rms_norm_eps": 1e-6,
                },
                precision="fp32",
                placement="cpu",
            ),
            "mlp_0": NodeSpec(
                plugin="rms_swiglu",
                kind="channel",
                config={"d_model": 32, "intermediate_size": 64, "rms_norm_eps": 1e-6},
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
                    "d_model": 32,
                    "vocab_size": 256,
                    "rms_norm_eps": 1e-6,
                    "tied_from": "encoder.embed.weight",
                },
                precision="fp32",
                placement="cpu",
            )
        },
    )
    return build_model(spec, mode="eval", profile=_CPU_PROFILE)


def test_run_agent_executes_tools_and_emits_schema_v1_events(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    gen = FakeGenerator([
        '<tool_call>{"name":"write_file","arguments":{"path":"note.txt","content":"hello"}}</tool_call>',
        "wrote note.txt",
    ])

    def checker(sb: MLSandbox, answer: str) -> bool:
        return (sb.root / "note.txt").read_text(encoding="utf-8") == "hello" and "note.txt" in answer

    with tempfile.TemporaryDirectory(prefix="farabi-agent-") as sb_dir:
        sb = MLSandbox(Path(sb_dir))
        result = run_agent(
            gen,
            sb,
            "Write hello to note.txt and confirm.",
            cfg=AgentConfig(max_steps=4, max_new_tokens=128, seed=1),
            checker=checker,
            events_path=events_path,
        )

    assert isinstance(result, AgentRunResult)
    assert result.success is True
    assert result.final_answer == "wrote note.txt"
    assert result.steps == 2
    assert result.malformed_calls == 0
    assert result.seconds >= 0.0
    assert len(result.turns) == 2
    assert result.turns[0]["tool_calls"] == [
        {"name": "write_file", "arguments": {"path": "note.txt", "content": "hello"}}
    ]
    assert result.turns[0]["tool_results"][0]["is_error"] is False
    assert result.turns[1]["tool_calls"] == []

    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [e["type"] for e in events] == ["agent_started", "agent_turn", "agent_turn", "agent_finished"]
    for ev in events:
        assert ev["schema_version"] == EVENT_SCHEMA_VERSION
        assert isinstance(ev["ts"], str) and ev["ts"]
        assert isinstance(ev["payload"], dict)
    assert events[0]["payload"]["sandbox_profile"] == "ml_bwrap"
    assert events[-1]["payload"]["success"] is True
    assert events[-1]["payload"]["steps"] == 2


def test_run_agent_handles_malformed_and_max_steps(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    gen = FakeGenerator([
        "<tool_call>{not valid json</tool_call>",
        '<tool_call>{"name":"unknown_tool","arguments":{}}</tool_call>',
        '<tool_call>{"name":"list_files","arguments":{}}</tool_call>',
    ])

    with tempfile.TemporaryDirectory(prefix="farabi-agent-max-") as sb_dir:
        sb = MLSandbox(Path(sb_dir))
        result = run_agent(
            gen,
            sb,
            "Do something impossible",
            cfg=AgentConfig(max_steps=3, max_new_tokens=64, seed=0),
            checker=lambda s, a: True,
            events_path=events_path,
        )

    assert result.final_answer is None
    assert result.success is False
    assert result.steps == 3
    assert result.malformed_calls == 2
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert events[-1]["type"] == "agent_finished"
    assert events[-1]["payload"]["success"] is False
    assert events[-1]["payload"]["malformed_calls"] == 2


@pytest.mark.parametrize("training", [True, False])
def test_graph_generator_runs_dual_mode_decode_without_transformers(training: bool) -> None:
    model = _make_tiny_modular_model()
    model.train(training)
    encode = lambda s: list(s.encode("utf-8"))
    decode = lambda ids: bytes(ids).decode("utf-8", errors="replace")

    messages = [{"role": "user", "content": "hi"}]
    max_new_tokens = 6
    gen = GraphGenerator(
        model,
        encode=encode,
        decode=decode,
        name="tiny-graph",
        parser_mode="strict-v1",
        eos_token_id=None,
        max_seq_len=64,
    )

    # Verify greedy KV-cached output matches manual full-sequence argmax step-by-step.
    had_transformers = "transformers" in sys.modules
    result = gen.generate(messages, None, max_new_tokens=max_new_tokens, seed=0)
    if not had_transformers:
        assert "transformers" not in sys.modules

    assert isinstance(result, GenResult)
    assert result.n_tokens == max_new_tokens
    assert result.malformed is False
    assert result.seconds >= 0.0

    prompt_text = gen.format_prompt(messages, None)
    seq = encode(prompt_text)
    expected_ids: list[int] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            inp = torch.tensor([seq], dtype=torch.long)
            out, _ = model(inp, None, ExecContext(mode="eval", seq_len=inp.size(1)))
            next_id = int(torch.argmax(out["logits"][:, -1, :], dim=-1).item())
            expected_ids.append(next_id)
            seq.append(next_id)

    assert result.text == decode(expected_ids)

    # Also verify eos_token_id halts early at the first occurrence of stop_id.
    stop_id = expected_ids[2]
    expected_stop_count = expected_ids.index(stop_id) + 1
    gen_eos = GraphGenerator(
        model,
        encode=encode,
        decode=decode,
        name="tiny-graph-eos",
        eos_token_id=stop_id,
    )
    res_eos = gen_eos.generate(messages, None, max_new_tokens=max_new_tokens, seed=0)
    assert res_eos.n_tokens == expected_stop_count
    assert res_eos.text == decode(expected_ids[: expected_stop_count - 1])
    # Both training and evaluation callers retain their original mode.
    assert model.training is training
    assert CoreState().memory_bytes() == 0

def test_single_token_context_has_no_room_for_a_completion() -> None:
    model = _make_tiny_modular_model()
    gen = GraphGenerator(model, encode=lambda _: [1, 2], decode=str, max_seq_len=1)
    result = gen.generate([], None, max_new_tokens=3, seed=0)
    assert (result.text, result.n_tokens) == ("", 0)


@pytest.mark.parametrize("reply", ["", "   "])
def test_blank_completion_fails_closed(tmp_path, reply):
    result = run_agent(FakeGenerator([reply]), MLSandbox(tmp_path), "hello",
                       checker=lambda *_: pytest.fail("blank answer reached checker"))
    assert result.final_answer is None and result.success is False
