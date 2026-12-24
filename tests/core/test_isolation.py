"""Ensure core, plugins, profiles, train, bench, agent, and HF-free adapter modules have zero HF/bnb imports."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_ROOTS = {"transformers", "bitsandbytes"}
SRC_FARABI_DIR = Path(__file__).resolve().parents[2] / "src" / "farabi"
ISOLATED_SUBDIRS = ("core", "plugins", "profiles", "train", "bench", "agent")
ISOLATED_ADAPTER_FILES = ("package.py", "parity.py", "export.py")


def _imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            roots.add(node.module.split(".", 1)[0])
    return roots


def test_core_plugins_bench_have_no_hf_or_bnb_imports() -> None:
    violations: dict[str, list[str]] = {}
    scanned_any = False
    for subdir in ISOLATED_SUBDIRS:
        target_dir = SRC_FARABI_DIR / subdir
        if not target_dir.exists():
            continue
        py_files = sorted(target_dir.rglob("*.py"))
        assert py_files, f"No Python files found under {target_dir}"
        scanned_any = True
        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            bad = sorted(_imported_roots(tree) & FORBIDDEN_ROOTS)
            if bad:
                violations[str(py_file.relative_to(SRC_FARABI_DIR))] = bad

    adapters_dir = SRC_FARABI_DIR / "adapters"
    for fname in ISOLATED_ADAPTER_FILES:
        py_file = adapters_dir / fname
        if not py_file.exists():
            continue
        scanned_any = True
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        bad = sorted(_imported_roots(tree) & FORBIDDEN_ROOTS)
        if bad:
            violations[str(py_file.relative_to(SRC_FARABI_DIR))] = bad

    assert scanned_any
    assert not violations, f"Forbidden imports in isolated packages: {violations}"
