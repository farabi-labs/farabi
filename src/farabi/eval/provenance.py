"""Run provenance: git state, optional kernel backends, and run metadata."""

import hashlib
import importlib.util
import subprocess
from pathlib import Path


def detect_kernel_backends() -> dict[str, str]:
    """Detect optional compiled sequence-kernel packages without importing them."""
    has_causal_conv1d = importlib.util.find_spec("causal_conv1d") is not None
    # flash-linear-attention installs as the top-level `fla` package.
    has_fla = (
        importlib.util.find_spec("fla") is not None
        or importlib.util.find_spec("flash_linear_attention") is not None
    )
    return {
        "causal_conv1d": "compiled" if has_causal_conv1d else "torch-fallback",
        "flash_linear_attention": "compiled" if has_fla else "torch-fallback",
    }


def collect_git_state(repo_root: Path | None = None) -> dict:
    """Return git HEAD SHA, dirty flag (tracked diff vs HEAD), and SHA-256 of the diff."""
    cwd = str(repo_root) if repo_root is not None else None
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            check=False,
        )
    except (FileNotFoundError, OSError):
        return {"git_sha": None, "git_dirty": False, "git_diff_hash": None}
    if rev.returncode != 0:
        return {"git_sha": None, "git_dirty": False, "git_diff_hash": None}
    git_sha = rev.stdout.decode("utf-8", errors="replace").strip() or None

    try:
        diff = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=cwd,
            capture_output=True,
            check=False,
        )
    except (FileNotFoundError, OSError):
        return {"git_sha": git_sha, "git_dirty": False, "git_diff_hash": None}
    if diff.returncode != 0 or not diff.stdout:
        return {"git_sha": git_sha, "git_dirty": False, "git_diff_hash": None}
    return {
        "git_sha": git_sha,
        "git_dirty": True,
        "git_diff_hash": hashlib.sha256(diff.stdout).hexdigest(),
    }


def build_provenance(
    *,
    parser_mode: str,
    norm_mode: str,
    extractor_version: str,
    decoding: str,
    thinking: bool,
    run_kind: str,
    sandbox_profile: str | None,
    wall_seconds: float,
    monotonic_seconds: float,
    idle_context_mib: float,
    sandbox_profiles: dict[str, str] | None = None,
) -> dict:
    """Assemble the provenance block recorded in every evaluation report."""
    git_state = collect_git_state()
    prov = {
        "git_sha": git_state["git_sha"],
        "git_dirty": git_state["git_dirty"],
        "git_diff_hash": git_state["git_diff_hash"],
        "parser_version": parser_mode,
        "norm_mode": norm_mode,
        "extractor_version": extractor_version,
        "decoding": decoding,
        "thinking": thinking,
        "run_kind": run_kind,
        "sandbox_profile": sandbox_profile,
        "kernel_backends": detect_kernel_backends(),
        "wall_seconds": wall_seconds,
        "monotonic_seconds": monotonic_seconds,
        "idle_context_mib": idle_context_mib,
    }
    if sandbox_profiles is not None:
        prov["sandbox_profiles"] = dict(sandbox_profiles)
    return prov
