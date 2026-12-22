"""Tests for HardwareProfile loading, fail-loud validation, and total-VRAM estimation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from farabi.profiles import (
    BYTES_PER_PARAM,
    SUPPORTED_LIVE_MODES,
    HardwareProfile,
    MemoryEstimate,
    estimate_graph_memory,
    load_profile,
    validate_precision_placement,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILES_DIR = REPO_ROOT / "profiles"
MIB = 1024 * 1024


def test_load_all_shipped_profiles() -> None:
    expected_files = {
        "8gb-laptop.yaml",
        "16gb-consumer.yaml",
        "24gb-workstation.yaml",
        "48gb-gpu.yaml",
        "80gb-h100.yaml",
        "multi-gpu-template.yaml",
    }
    found_files = {p.name for p in PROFILES_DIR.glob("*.yaml")}
    assert found_files == expected_files

    profiles: dict[str, HardwareProfile] = {
        name: load_profile(PROFILES_DIR / name) for name in sorted(expected_files)
    }

    laptop = profiles["8gb-laptop.yaml"]
    assert laptop.id == "8gb-laptop"
    assert laptop.vram_total_mib == 8151
    assert laptop.torch_usable_mib == 8123
    assert laptop.idle_context_mib == 550
    assert laptop.vram_budget_mib == 7500
    assert laptop.ram_gb == 15.3
    assert laptop.target_context == 8192
    assert laptop.allow_cpu_offload is True
    assert laptop.num_gpus == 1
    assert laptop.measured is True

    for name, profile in profiles.items():
        if name == "8gb-laptop.yaml":
            continue
        assert profile.measured is False, f"{name} must be unmeasured"
        assert profile.idle_context_mib < profile.vram_budget_mib <= profile.vram_total_mib
        assert profile.ram_gb > 0
        assert profile.target_context > 0
        assert profile.num_gpus >= 1

    assert profiles["multi-gpu-template.yaml"].num_gpus > 1


def test_load_profile_rejects_bad_schema(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("- not-a-mapping\n")
    with pytest.raises(ValueError, match="mapping"):
        load_profile(bad_file)

    missing_keys = tmp_path / "missing.yaml"
    missing_keys.write_text(yaml.safe_dump({"id": "tiny"}))
    with pytest.raises(ValueError, match="missing keys"):
        load_profile(missing_keys)

    unknown_key = tmp_path / "unknown.yaml"
    unknown_key.write_text(
        yaml.safe_dump(
            {
                "id": "tiny",
                "vram_total_mib": 8000,
                "torch_usable_mib": None,
                "idle_context_mib": 500,
                "vram_budget_mib": 7000,
                "ram_gb": 16.0,
                "target_context": 4096,
                "allow_cpu_offload": True,
                "extra": 123,
            }
        )
    )
    with pytest.raises(ValueError, match="unknown keys"):
        load_profile(unknown_key)

    bad_usable = tmp_path / "bad_usable.yaml"
    bad_usable.write_text(
        yaml.safe_dump(
            {
                "id": "tiny",
                "vram_total_mib": 8000,
                "torch_usable_mib": 8100,
                "idle_context_mib": 500,
                "vram_budget_mib": 7000,
                "ram_gb": 16.0,
                "target_context": 4096,
                "allow_cpu_offload": True,
            }
        )
    )
    with pytest.raises(ValueError, match="torch_usable_mib"):
        load_profile(bad_usable)

    bad_budget = tmp_path / "bad_budget.yaml"
    bad_budget.write_text(
        yaml.safe_dump(
            {
                "id": "tiny",
                "vram_total_mib": 8000,
                "torch_usable_mib": 7900,
                "idle_context_mib": 500,
                "vram_budget_mib": 8500,
                "ram_gb": 16.0,
                "target_context": 4096,
                "allow_cpu_offload": True,
            }
        )
    )
    with pytest.raises(ValueError, match="vram_budget_mib"):
        load_profile(bad_budget)

    for non_finite in (".nan", ".inf", "-.inf"):
        bad_ram = tmp_path / f"bad_ram_{non_finite.strip('.-')}.yaml"
        bad_ram.write_text(
            "id: tiny\n"
            "vram_total_mib: 8000\n"
            "torch_usable_mib: 7900\n"
            "idle_context_mib: 500\n"
            "vram_budget_mib: 7000\n"
            f"ram_gb: {non_finite}\n"
            "target_context: 4096\n"
            "allow_cpu_offload: true\n"
        )
        with pytest.raises(ValueError, match="ram_gb"):
            load_profile(bad_ram)


def test_validate_accepts_all_supported_live_modes() -> None:
    expected = frozenset(
        (prec, dev, mode)
        for prec in ("fp32", "bf16")
        for dev in ("cuda", "cpu")
        for mode in ("train", "eval", "decode")
    )
    assert SUPPORTED_LIVE_MODES == expected

    nodes = {
        "enc": {"precision": "fp32", "placement": "cuda:0"},
        "mix": {"precision": "bf16", "placement": "cuda"},
        "mem": {"precision": "fp32", "placement": "cpu"},
        "out": {"precision": "bf16", "placement": "cpu"},
    }
    for mode in ("train", "eval", "decode"):
        assert validate_precision_placement(nodes, mode=mode, allow_cpu_offload=True) == []


def test_validate_rejects_unimplemented_precision_and_placement() -> None:
    nodes = {
        "n_fp8": {"precision": "fp8", "placement": "cuda:0"},
        "n_int8": {"precision": "int8", "placement": "cuda"},
        "n_nf4": {"precision": "nf4", "placement": "cuda:0"},
        "n_disk": {"precision": "bf16", "placement": "disk-paged"},
        "n_cpu": {"precision": "bf16", "placement": "cpu"},
        "n_missing_prec": {"placement": "cuda:0"},
        "n_missing_place": {"precision": "bf16"},
    }
    for mode in ("train", "eval", "decode"):
        errors = validate_precision_placement(nodes, mode=mode, allow_cpu_offload=False)
        joined = "\n".join(errors)

        for node_id, expected_tuple in (
            ("n_fp8", f"('fp8', 'cuda', '{mode}')"),
            ("n_int8", f"('int8', 'cuda', '{mode}')"),
            ("n_nf4", f"('nf4', 'cuda', '{mode}')"),
            ("n_disk", f"('bf16', 'disk-paged', '{mode}')"),
        ):
            assert any(node_id in e and expected_tuple in e for e in errors), (
                f"missing error for {node_id} {expected_tuple} in:\n{joined}"
            )

        assert any("n_cpu" in e and "offload" in e.lower() for e in errors), joined
        assert any("n_missing_prec" in e and "precision" in e for e in errors), joined
        assert any("n_missing_place" in e and "placement" in e for e in errors), joined


def test_validate_rejects_invalid_mode_and_bad_cuda_device() -> None:
    nodes = {
        "bad_dev": {"precision": "bf16", "placement": "cuda:foo"},
    }
    errors = validate_precision_placement(nodes, mode="eval", allow_cpu_offload=True)
    assert len(errors) == 1
    assert "bad_dev" in errors[0]
    assert "('bf16', 'cuda:foo', 'eval')" in errors[0]

    ok_nodes = {"ok": {"precision": "bf16", "placement": "cuda:0"}}
    mode_errors = validate_precision_placement(ok_nodes, mode="compile", allow_cpu_offload=True)
    assert len(mode_errors) == 1
    assert "ok" in mode_errors[0]
    assert "('bf16', 'cuda', 'compile')" in mode_errors[0]


def test_estimate_graph_memory_flags_total_vram_over_budget() -> None:
    laptop = load_profile(PROFILES_DIR / "8gb-laptop.yaml")
    spec = {
        "nodes": {
            "weights_block": {
                "precision": "bf16",
                "placement": "cuda:0",
                "estimated_bytes": {
                    "weights": 5000 * MIB,
                    "state": 1000 * MIB,
                    "transient": 1100 * MIB,
                },
            }
        }
    }
    est = estimate_graph_memory(spec, laptop)
    assert isinstance(est, MemoryEstimate)
    assert est.weights_mib == 5000.0
    assert est.state_mib == 1000.0
    assert est.transient_mib == 1100.0
    assert est.idle_context_mib == 550.0
    assert est.total_estimated_mib == 7650.0
    assert est.fits is False
    assert est.breakdown == {"weights_block": 7100.0}


def test_estimate_graph_memory_formula_and_overrides() -> None:
    assert BYTES_PER_PARAM == {
        "fp32": 4.0,
        "bf16": 2.0,
        "fp8": 1.0,
        "int8": 1.0,
        "nf4": 0.5625,
    }
    profile = HardwareProfile(
        id="test-gpu",
        vram_total_mib=8192,
        torch_usable_mib=8192,
        idle_context_mib=500,
        vram_budget_mib=1000,
        ram_gb=16.0,
        target_context=512,
        allow_cpu_offload=True,
    )
    # 1 MiB of params at each precision + state/transient per token + CPU node excluded.
    spec = {
        "nodes": {
            "p_fp32": {"precision": "fp32", "placement": "cuda:0", "param_count": 25 * MIB // 1},
            "p_bf16": {"precision": "bf16", "placement": "cuda", "param_count": 50 * MIB},
            "p_fp8": {"precision": "fp8", "placement": "cuda:0", "param_count": 100 * MIB},
            "p_int8": {"precision": "int8", "placement": "cuda:0", "param_count": 100 * MIB},
            "p_nf4": {
                "precision": "nf4",
                "placement": "cuda:0",
                "param_count": 16 * MIB,
                "state_bytes_per_token": 1024,
                "transient_bytes_per_token": 512,
            },
            "num_override": {
                "precision": "bf16",
                "placement": "cuda:0",
                "estimated_bytes": 91 * MIB,
            },
            "offloaded": {
                "precision": "fp32",
                "placement": "cpu",
                "param_count": 1000 * MIB,
            },
        }
    }
    est = estimate_graph_memory(spec, profile, batch_size=2, seq_len=1024)
    # Weights: 100 + 100 + 100 + 100 + 9 + 91 = 500 MiB
    assert est.weights_mib == 500.0
    # State: 2 * 1024 * 1024 = 2 MiB; Transient: 2 * 1024 * 512 = 1 MiB
    assert est.state_mib == 2.0
    assert est.transient_mib == 1.0
    assert est.total_estimated_mib == 1003.0
    assert est.fits is False
    assert "offloaded" not in est.breakdown or est.breakdown["offloaded"] == 0.0

    # Boundary: exact equality fits is True.
    exact_profile = HardwareProfile(
        id="exact-gpu",
        vram_total_mib=8192,
        torch_usable_mib=8192,
        idle_context_mib=500,
        vram_budget_mib=1003,
        ram_gb=16.0,
        target_context=512,
        allow_cpu_offload=True,
    )
    est_exact = estimate_graph_memory(spec, exact_profile, batch_size=2, seq_len=1024)
    assert est_exact.total_estimated_mib == 1003.0
    assert est_exact.fits is True

    # Unknown precision fails loudly.
    with pytest.raises(ValueError, match="bad_prec"):
        estimate_graph_memory(
            {"nodes": {"n": {"precision": "bad_prec", "param_count": 10}}},
            profile,
        )

    # Missing precision with param_count fails loudly.
    with pytest.raises(ValueError, match="precision"):
        estimate_graph_memory(
            {"nodes": {"n": {"param_count": 10}}},
            profile,
        )

    # Unknown keys in estimated_bytes fail loudly instead of silently defaulting to 0.0.
    with pytest.raises(ValueError, match="typo_node.*weigths|weigths.*typo_node"):
        estimate_graph_memory(
            {"nodes": {"typo_node": {"estimated_bytes": {"weigths": 1024}}}},
            profile,
        )

    # NaN / Inf values in numeric estimate fields fail loudly.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="estimated_bytes"):
            estimate_graph_memory(
                {"nodes": {"bad_num": {"estimated_bytes": {"weights": bad_val}}}},
                profile,
            )
        with pytest.raises(ValueError, match="param_count"):
            estimate_graph_memory(
                {"nodes": {"bad_num": {"precision": "bf16", "param_count": bad_val}}},
                profile,
            )


def test_profiles_package_has_no_heavy_imports() -> None:
    code = (
        "import sys; import farabi.profiles; "
        "heavy = [m for m in ('torch', 'transformers', 'bitsandbytes') if m in sys.modules]; "
        "assert not heavy, f'unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
