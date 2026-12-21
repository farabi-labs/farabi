"""Ensure farabi.core has zero imports from transformers or bitsandbytes."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_ROOTS = {"transformers", "bitsandbytes"}
CORE_DIR = Path(__file__).resolve().parents[2] / "src" / "farabi" / "core"


def _imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            roots.add(node.module.split(".", 1)[0])
    return roots


def test_core_has_no_hf_or_bnb_imports() -> None:
    py_files = sorted(CORE_DIR.rglob("*.py"))
    assert py_files, f"No Python files found under {CORE_DIR}"

    violations: dict[str, list[str]] = {}
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        bad = sorted(_imported_roots(tree) & FORBIDDEN_ROOTS)
        if bad:
            violations[str(py_file.relative_to(CORE_DIR))] = bad

    assert not violations, f"Forbidden imports in src/farabi/core/: {violations}"
