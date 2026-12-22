"""Tests for shipped post-Transformer GraphSpec configs and `farabi bench scratch`."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

from farabi.bench.scratch_compare import compare_scratch_graphs
from farabi.cli import main
from farabi.core.graph import load_graph_spec, validate_graph_with_estimate
from farabi.plugins import register_builtin_plugins
from farabi.profiles import load_profile

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPHS_DIR = REPO_ROOT / "configs" / "graphs"
PROFILE_8GB = REPO_ROOT / "profiles" / "8gb-laptop.yaml"

EXPECTED_GRAPH_FILES = (
    "micro-transformer-baseline.yaml",
    "micro-hybrid-deltanet.yaml",
    "micro-looped-transformer.yaml",
    "micro-moe-sparse.yaml",
    "micro-memory-augmented.yaml",
)

REQUIRED_RESULT_KEYS = {
    "graph_id",
    "distinct_params",
    "active_per_token",
    "val_loss",
    "steps",
    "wall_seconds",
    "monotonic_seconds",
    "peak_vram_mib",
    "tokens_per_s",
    "kernel_backends",
    "hardware",
}


def _write_synthetic_bytes(path: Path, n_bytes: int = 2048) -> Path:
    pattern = bytes((i * 37 + 13) % 256 for i in range(n_bytes))
    path.write_bytes(pattern)
    return path


def test_all_shipped_post_transformer_configs_validate_on_8gb_laptop() -> None:
    register_builtin_plugins()
    profile = load_profile(PROFILE_8GB)

    yaml_paths = sorted(GRAPHS_DIR.glob("*.yaml"))
    assert {p.name for p in yaml_paths} == set(EXPECTED_GRAPH_FILES)

    for yaml_path in yaml_paths:
        spec = load_graph_spec(yaml_path)
        assert spec.target_profile == "8gb-laptop"
        assert spec.encoder.precision == "bf16"
        assert spec.encoder.placement == "cuda:0"
        for node in spec.nodes.values():
            assert node.precision == "bf16"
            assert node.placement == "cuda:0"
        if spec.memory is not None:
            assert spec.memory.precision == "bf16"
            assert spec.memory.placement == "cuda:0"
        for readout in spec.readouts.values():
            assert readout.precision == "bf16"
            assert readout.placement == "cuda:0"

        errors, estimate = validate_graph_with_estimate(spec, profile, mode="eval")
        assert errors == [], f"{yaml_path.name} failed validation: {errors}"
        assert estimate is not None
        assert estimate.fits is True
        assert estimate.weights_mib > 0.0

        train_errors, train_estimate = validate_graph_with_estimate(spec, profile, mode="train")
        assert train_errors == [], f"{yaml_path.name} failed train validation: {train_errors}"
        assert train_estimate is not None
        assert train_estimate.fits is True


def test_compare_scratch_graphs_cpu_returns_fair_metrics_table(tmp_path: Path) -> None:
    data_path = _write_synthetic_bytes(tmp_path / "corpus.bin", n_bytes=2048)
    out_path = tmp_path / "reports" / "compare.json"
    profile = load_profile(PROFILE_8GB)
    graph_paths = [
        GRAPHS_DIR / "micro-transformer-baseline.yaml",
        GRAPHS_DIR / "micro-hybrid-deltanet.yaml",
    ]

    rows = compare_scratch_graphs(
        graph_paths,
        profile=profile,
        data_path=data_path,
        max_steps=3,
        max_minutes=1.0,
        seq_len=32,
        batch_size=4,
        seed=0,
        device="cpu",
        precision="fp32",
        out_path=out_path,
    )

    assert len(rows) == 2
    assert [r["graph_id"] for r in rows] == [
        "micro-transformer-baseline",
        "micro-hybrid-deltanet",
    ]
    for row in rows:
        assert REQUIRED_RESULT_KEYS.issubset(row.keys())
        assert row["distinct_params"] > 0
        assert row["active_per_token"] > 0
        assert math.isfinite(row["val_loss"])
        assert row["steps"] == 3
        assert row["wall_seconds"] >= 0.0
        assert row["monotonic_seconds"] >= 0.0
        assert row["peak_vram_mib"] == 0.0
        assert row["tokens_per_s"] > 0.0
        assert isinstance(row["kernel_backends"], dict)
        assert "causal_conv1d" in row["kernel_backends"]
        assert "flash_linear_attention" in row["kernel_backends"]
        assert isinstance(row["hardware"], dict)
        assert "torch" in row["hardware"]

    assert out_path.exists()
    persisted = json.loads(out_path.read_text(encoding="utf-8"))
    assert persisted == rows


def _write_tiny_cpu_graph(path: Path, graph_id: str) -> Path:
    data = {
        "schema_version": 1,
        "id": graph_id,
        "description": "Tiny CPU test graph.",
        "license": "MIT",
        "origin": "scratch",
        "target_profile": "8gb-laptop",
        "encoder": {
            "plugin": "byte",
            "kind": "encoder",
            "precision": "fp32",
            "placement": "cpu",
            "config": {"vocab_size": 256, "d_model": 32, "max_seq_len": 8192},
        },
        "nodes": {
            "attn_0": {
                "plugin": "softmax_attn",
                "kind": "mixer",
                "precision": "fp32",
                "placement": "cpu",
                "config": {"d_model": 32, "n_heads": 2, "n_kv_heads": 1, "bias": False},
            },
            "mlp_0": {
                "plugin": "mlp",
                "kind": "channel",
                "precision": "fp32",
                "placement": "cpu",
                "config": {"d_model": 32, "expansion": 2, "activation": "gelu"},
            },
        },
        "depth_schedule": {"plugin": "sequential", "steps": ["attn_0", "mlp_0"]},
        "memory": None,
        "readouts": {
            "lm_head": {
                "plugin": "lm_head",
                "kind": "readout",
                "precision": "fp32",
                "placement": "cpu",
                "config": {
                    "d_model": 32,
                    "vocab_size": 256,
                    "tied_from": "encoder.embed.weight",
                },
            }
        },
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_cli_bench_scratch_runs_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_path = _write_synthetic_bytes(tmp_path / "corpus.bin", n_bytes=1024)
    g1 = _write_tiny_cpu_graph(tmp_path / "g1.yaml", "tiny-a")
    g2 = _write_tiny_cpu_graph(tmp_path / "g2.yaml", "tiny-b")
    out_path = tmp_path / "cli_out.json"

    rc = main(
        [
            "bench",
            "scratch",
            "--graphs",
            f"{g1},{g2}",
            "--profile",
            str(PROFILE_8GB),
            "--data",
            str(data_path),
            "--steps",
            "2",
            "--minutes",
            "1",
            "--device",
            "cpu",
            "--seq-len",
            "16",
            "--batch-size",
            "2",
            "--seed",
            "7",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list)
    assert [row["graph_id"] for row in payload] == ["tiny-a", "tiny-b"]
    for row in payload:
        assert REQUIRED_RESULT_KEYS.issubset(row.keys())
        assert math.isfinite(row["val_loss"])
        assert row["steps"] == 2

    assert out_path.exists()
    assert json.loads(out_path.read_text(encoding="utf-8")) == payload


def test_compare_scratch_graphs_rejects_device_placement_mismatch_without_build_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import farabi.train.scratch as scratch_mod

    data_path = _write_synthetic_bytes(tmp_path / "corpus.bin", n_bytes=2048)
    profile = load_profile(PROFILE_8GB)

    def _forbidden_build_model(*args: object, **kwargs: object) -> object:
        raise AssertionError("build_model must not be called on device/placement mismatch")

    monkeypatch.setattr(scratch_mod, "build_model", _forbidden_build_model)

    with pytest.raises(ValueError, match=r"placement.*device|device.*placement"):
        compare_scratch_graphs(
            [GRAPHS_DIR / "micro-transformer-baseline.yaml"],
            profile=profile,
            data_path=data_path,
            max_steps=1,
            max_minutes=1.0,
            seq_len=32,
            batch_size=2,
            seed=0,
            device="cpu",
            precision=None,
        )
