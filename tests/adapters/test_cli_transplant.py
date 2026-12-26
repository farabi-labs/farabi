"""Tests for `farabi transplant` and `farabi distill node` CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from farabi.adapters.llama_like import build_llama_like_spec, map_llama_like_state_dict
from farabi.cli import main
from farabi.core.graph import save_graph_spec

_TINY_PROFILE_YAML = """\
id: tiny-cpu
vram_total_mib: 8192
torch_usable_mib: 7500
idle_context_mib: 0
vram_budget_mib: 7500
ram_gb: 16.0
target_context: 64
allow_cpu_offload: true
num_gpus: 1
measured: false
"""


def _write_tiny_package(tmp_path: Path, *, parity_passed: bool | None = True) -> Path:
    torch.manual_seed(17)
    cfg = Qwen2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        rope_theta=1e6,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    hf_model = Qwen2ForCausalLM(cfg).eval()
    spec = build_llama_like_spec(
        hf_model.config.to_dict(),
        graph_id="tiny-qwen2-cli",
        target_profile="tiny-cpu",
        precision="fp32",
        placement="cpu",
        license="apache-2.0",
        source_weights={
            "format": "safetensors",
            "path": "model.safetensors",
            "adapter": "llama_like",
            "donor_id": "in-memory/tiny-qwen2",
        },
    )
    mapped = map_llama_like_state_dict(hf_model.state_dict(), spec)
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    save_graph_spec(spec, pkg_dir / "graph.yaml")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in mapped.items()},
        str(pkg_dir / "model.safetensors"),
    )
    if parity_passed is not None:
        (pkg_dir / "provenance.json").write_text(
            json.dumps({"donor_id": "in-memory/tiny-qwen2", "parity_passed": parity_passed}),
            encoding="utf-8",
        )
    return pkg_dir


def test_cli_transplant_and_distill_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_t:
        main(["transplant", "--help"])
    assert exc_t.value.code == 0
    out_t = capsys.readouterr().out
    assert "--model" in out_t
    assert "--verify-parity" in out_t
    assert "--local-files-only" in out_t

    with pytest.raises(SystemExit) as exc_d:
        main(["distill", "node", "--help"])
    assert exc_d.value.code == 0
    out_d = capsys.readouterr().out
    assert "--package" in out_d
    assert "--plugin-config" in out_d
    assert "--cache-dir" in out_d


def test_cli_distill_node_cpu_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pkg_dir = _write_tiny_package(tmp_path)
    profile_path = tmp_path / "tiny-cpu.yaml"
    profile_path.write_text(_TINY_PROFILE_YAML, encoding="utf-8")

    # Build a corpus with distinct byte sequences across train and val halves.
    corpus_bytes = bytes((i * 37 + (i // 16) * 13) % 256 for i in range(512))
    data_path = tmp_path / "corpus.txt"
    data_path.write_bytes(corpus_bytes)

    cache_dir = tmp_path / "cache"
    out_weights = tmp_path / "out" / "attn_1_conv.safetensors"
    events_path = tmp_path / "events.jsonl"

    rc = main(
        [
            "distill",
            "node",
            "--package",
            str(pkg_dir),
            "--profile",
            str(profile_path),
            "--node",
            "attn_1",
            "--plugin",
            "causal_conv",
            "--kind",
            "mixer",
            "--plugin-config",
            json.dumps({"d_model": 64, "kernel_size": 4, "expansion": 2}),
            "--data",
            str(data_path),
            "--steps",
            "3",
            "--seq-len",
            "16",
            "--batch-size",
            "4",
            "--device",
            "cpu",
            "--cache-dir",
            str(cache_dir),
            "--out",
            str(out_weights),
            "--events",
            str(events_path),
            "--cache-dtype",
            "fp32",
            "--val-fraction",
            "0.25",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    for key in (
        "node_id",
        "replacement_plugin",
        "train_loss",
        "val_mse",
        "val_cosine",
        "steps",
        "wall_seconds",
        "monotonic_seconds",
        "peak_vram_mib",
        "idle_context_mib",
        "total_estimated_mib",
        "kernel_backends",
        "weights_path",
    ):
        assert key in payload

    assert payload["node_id"] == "attn_1"
    assert payload["replacement_plugin"] == "causal_conv"
    assert payload["steps"] == 3
    assert Path(payload["weights_path"]) == out_weights
    assert out_weights.is_file()
    saved_sd = load_file(str(out_weights), device="cpu")
    assert saved_sd
    for tensor in saved_sd.values():
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()
    assert events_path.is_file()


def test_cli_distill_node_rejects_unverified_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile_path = tmp_path / "tiny-cpu.yaml"
    profile_path.write_text(_TINY_PROFILE_YAML, encoding="utf-8")
    data_path = tmp_path / "corpus.txt"
    data_path.write_bytes(bytes((i * 37 + (i // 16) * 13) % 256 for i in range(512)))

    base_args = [
        "distill",
        "node",
        "--profile",
        str(profile_path),
        "--node",
        "attn_1",
        "--plugin",
        "causal_conv",
        "--kind",
        "mixer",
        "--plugin-config",
        json.dumps({"d_model": 64, "kernel_size": 4, "expansion": 2}),
        "--data",
        str(data_path),
        "--steps",
        "1",
        "--seq-len",
        "16",
        "--batch-size",
        "4",
        "--device",
        "cpu",
        "--cache-dtype",
        "fp32",
        "--val-fraction",
        "0.25",
    ]

    pkg_false = _write_tiny_package(tmp_path / "unverified", parity_passed=False)
    with pytest.raises(ValueError, match="parity verification"):
        main([
            *base_args,
            "--package", str(pkg_false),
            "--cache-dir", str(tmp_path / "c1"),
            "--out", str(tmp_path / "o1.safetensors"),
        ])

    pkg_missing = _write_tiny_package(tmp_path / "missing_prov", parity_passed=None)
    with pytest.raises(ValueError, match="provenance.json"):
        main([
            *base_args,
            "--package", str(pkg_missing),
            "--cache-dir", str(tmp_path / "c2"),
            "--out", str(tmp_path / "o2.safetensors"),
        ])

    # Explicit --allow-unverified opts out intentionally.
    rc = main([
        *base_args,
        "--package", str(pkg_false),
        "--cache-dir", str(tmp_path / "c3"),
        "--out", str(tmp_path / "o3.safetensors"),
        "--allow-unverified",
    ])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["steps"] == 1


def test_cli_transplant_rejects_invalid_prompt_count_before_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import farabi.adapters

    called = False

    def _boom(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("transplant_hf_model must not be called")

    monkeypatch.setattr(farabi.adapters, "transplant_hf_model", _boom)
    out_dir = tmp_path / "should_not_exist"
    rc = main([
        "transplant",
        "--model", "in-memory/tiny",
        "--profile", "profiles/8gb-laptop.yaml",
        "--precision", "bf16",
        "--placement", "cuda:0",
        "--out", str(out_dir),
        "--verify-parity",
        "--prompt-count", "9",
    ])
    assert rc == 2
    assert not called
    assert not out_dir.exists()


def test_cli_transplant_verify_parity_rejects_dual_model_over_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import farabi.adapters
    import farabi.core.graph
    from farabi.profiles.estimate import MemoryEstimate

    pkg_dir = _write_tiny_package(tmp_path, parity_passed=False)

    monkeypatch.setattr(farabi.adapters, "transplant_hf_model", lambda *a, **kw: pkg_dir)
    monkeypatch.setattr(
        farabi.core.graph,
        "validate_graph_with_estimate",
        lambda spec, profile, mode="eval": (
            [],
            MemoryEstimate(
                weights_mib=4000.0,
                state_mib=100.0,
                transient_mib=0.0,
                idle_context_mib=550.0,
                total_estimated_mib=4650.0,
                fits=True,
                breakdown={},
            ),
        ),
    )
    monkeypatch.setattr(
        farabi.adapters,
        "load_graph_package",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not load models over budget")),
    )

    rc = main([
        "transplant",
        "--model", "in-memory/big-3b",
        "--profile", "profiles/8gb-laptop.yaml",
        "--precision", "bf16",
        "--placement", "cuda:0",
        "--out", str(pkg_dir),
        "--verify-parity",
    ])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is False
    assert any("Dual-model parity verification requires" in e for e in payload["errors"])
    prov = json.loads((pkg_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["parity_passed"] is False


def test_cli_transplant_verify_parity_cpu_writes_parity_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import transformers

    torch.manual_seed(29)
    cfg = Qwen2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        rope_theta=1e6,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    tiny = Qwen2ForCausalLM(cfg).eval()
    profile_path = tmp_path / "tiny-cpu.yaml"
    profile_path.write_text(_TINY_PROFILE_YAML, encoding="utf-8")
    out_dir = tmp_path / "verified_pkg"

    class _FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            del add_special_tokens
            return [b % 256 for b in text.encode("utf-8")[:8]]

    model_load_kwargs: list[dict[str, object]] = []

    def _fake_model(*a, **kw):
        model_load_kwargs.append(dict(kw))
        return tiny

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: tiny.config)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", _fake_model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _FakeTokenizer())

    rc = main([
        "transplant",
        "--model", "in-memory/tiny-qwen2",
        "--profile", str(profile_path),
        "--precision", "fp32",
        "--placement", "cpu",
        "--out", str(out_dir),
        "--verify-parity",
        "--prompt-count", "2",
        "--local-files-only",
    ])
    assert rc == 0
    assert len(model_load_kwargs) == 2
    assert all(kw.get("use_kernels") is False for kw in model_load_kwargs)
    payload = json.loads(capsys.readouterr().out)
    assert payload["parity"]["passed"] is True
    assert payload["parity"]["n_prompts"] == 2
    prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["parity_passed"] is True
    assert prov["parity"]["passed"] is True


def test_cli_distill_node_validates_args_before_loading_donor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import farabi.adapters.package

    pkg_dir = _write_tiny_package(tmp_path)
    profile_path = tmp_path / "tiny-cpu.yaml"
    profile_path.write_text(_TINY_PROFILE_YAML, encoding="utf-8")
    data_path = tmp_path / "corpus.txt"
    data_path.write_bytes(bytes((i * 37 + (i // 16) * 13) % 256 for i in range(512)))

    monkeypatch.setattr(
        farabi.adapters.package,
        "load_graph_package",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("load_graph_package must not be called on invalid args")
        ),
    )

    def _base(**overrides: str) -> list[str]:
        opts = {
            "--package": str(pkg_dir),
            "--profile": str(profile_path),
            "--node": "attn_1",
            "--plugin": "causal_conv",
            "--kind": "mixer",
            "--plugin-config": json.dumps({"d_model": 64, "kernel_size": 4, "expansion": 2}),
            "--data": str(data_path),
            "--steps": "1",
            "--seq-len": "16",
            "--batch-size": "4",
            "--device": "cpu",
            "--cache-dir": str(tmp_path / "cache"),
            "--out": str(tmp_path / "out.safetensors"),
        }
        opts.update(overrides)
        argv = ["distill", "node"]
        for k, v in opts.items():
            argv.extend([k, v])
        return argv

    bad_cases = [
        {"--steps": "0"},
        {"--lr": "0"},
        {"--cosine-weight": "-0.1"},
        {"--max-minutes": "0"},
        {"--device": "bogus_device"},
        {"--plugin-config": "{not valid json"},
        {"--node": "missing_node"},
        {"--plugin": "nonexistent_plugin"},
    ]
    for override in bad_cases:
        rc = main(_base(**override))
        assert rc == 2, f"expected rc=2 for {override}, got {rc}"
        err = capsys.readouterr().err
        assert "farabi distill node:" in err, f"missing stderr message for {override}: {err!r}"
