import subprocess
from pathlib import Path

from farabi.eval.provenance import (
    build_provenance,
    collect_git_state,
    detect_kernel_backends,
)


def test_detect_kernel_backends_returns_known_keys():
    backends = detect_kernel_backends()
    assert set(backends.keys()) == {"causal_conv1d", "flash_linear_attention"}
    assert set(backends.values()) <= {"compiled", "torch-fallback"}


def test_collect_git_state_reports_sha_and_dirty_flag(tmp_path: Path):
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test User")
    tracked = tmp_path / "file.txt"
    tracked.write_text("hello\n")
    git("add", "file.txt")
    git("commit", "-m", "init")

    clean = collect_git_state(tmp_path)
    assert isinstance(clean["git_sha"], str) and len(clean["git_sha"]) >= 7
    assert clean["git_dirty"] is False
    assert clean["git_diff_hash"] is None

    tracked.write_text("changed\n")
    dirty = collect_git_state(tmp_path)
    assert dirty["git_sha"] == clean["git_sha"]
    assert dirty["git_dirty"] is True
    assert isinstance(dirty["git_diff_hash"], str) and len(dirty["git_diff_hash"]) == 64


def test_collect_git_state_non_repo_is_safe(tmp_path: Path):
    state = collect_git_state(tmp_path)
    assert state == {"git_sha": None, "git_dirty": False, "git_diff_hash": None}


def test_build_provenance_populates_expected_fields():
    prov = build_provenance(
        parser_mode="strict-v1",
        norm_mode="bfcl-loose",
        extractor_version="v2-marker-then-last",
        decoding="greedy",
        thinking=False,
        run_kind="full",
        sandbox_profile="stdlib-bwrap-v1",
        wall_seconds=1.5,
        monotonic_seconds=1.25,
        idle_context_mib=550.0,
    )
    assert prov["parser_version"] == "strict-v1"
    assert prov["norm_mode"] == "bfcl-loose"
    assert prov["extractor_version"] == "v2-marker-then-last"
    assert prov["decoding"] == "greedy"
    assert prov["thinking"] is False
    assert prov["run_kind"] == "full"
    assert prov["sandbox_profile"] == "stdlib-bwrap-v1"
    assert prov["wall_seconds"] == 1.5
    assert prov["monotonic_seconds"] == 1.25
    assert prov["idle_context_mib"] == 550.0
    assert set(prov["kernel_backends"].keys()) == {"causal_conv1d", "flash_linear_attention"}
    assert "git_sha" in prov and "git_dirty" in prov and "git_diff_hash" in prov
