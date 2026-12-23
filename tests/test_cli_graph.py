"""Tests for `farabi graph validate` CLI command."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from farabi.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_YAML = REPO_ROOT / "configs" / "graphs" / "micro-transformer-baseline.yaml"
PROFILE_8GB = REPO_ROOT / "profiles" / "8gb-laptop.yaml"


def test_cli_graph_validate_accepts_baseline_and_rejects_fp8(tmp_path, capsys):
    rc = main(
        [
            "graph",
            "validate",
            "--graph",
            str(BASELINE_YAML),
            "--profile",
            str(PROFILE_8GB),
            "--mode",
            "eval",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert "total_estimated_mib" in payload["estimate"]
    assert payload["estimate"]["weights_mib"] > 0.0
    assert payload["estimate"]["state_mib"] > 0.0
    assert payload["estimate"]["fits"] is True

    bad_data = yaml.safe_load(BASELINE_YAML.read_text(encoding="utf-8"))
    bad_data["encoder"]["precision"] = "fp8"
    for node_cfg in bad_data["nodes"].values():
        node_cfg["precision"] = "fp8"
    for ro_cfg in bad_data["readouts"].values():
        ro_cfg["precision"] = "fp8"
    bad_yaml = tmp_path / "bad-fp8.yaml"
    bad_yaml.write_text(yaml.safe_dump(bad_data, sort_keys=False), encoding="utf-8")

    rc_bad = main(
        [
            "graph",
            "validate",
            "--graph",
            str(bad_yaml),
            "--profile",
            str(PROFILE_8GB),
        ]
    )
    assert rc_bad == 1
    out_bad = capsys.readouterr().out
    bad_payload = json.loads(out_bad)
    assert bad_payload["valid"] is False
    assert bad_payload["errors"]
    assert "fp8" in json.dumps(bad_payload["errors"])


def test_cli_plugins_list_outputs_builtin_plugins_json(capsys):
    rc = main(["plugins", "list"])
    assert rc == 0
    plugins = json.loads(capsys.readouterr().out)
    assert isinstance(plugins, list)
    names = {entry["name"] for entry in plugins}
    assert "softmax_attn" in names
    assert "byte" in names


def test_cli_version_flag(capsys):
    import pytest
    from farabi import __version__

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
