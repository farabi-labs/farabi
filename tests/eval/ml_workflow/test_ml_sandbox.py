"""Tests for the separate `ml_bwrap` sandbox profile (`MLSandbox`)."""

from __future__ import annotations

import os
from pathlib import Path
import time

from farabi.eval.ml_workflow import ML_SANDBOX_PROFILE, MLSandbox
from farabi.eval.sandbox.tools import PYTHON_MEMORY_BYTES, PYTHON_TIMEOUT_S, Sandbox
from farabi.eval.types import ToolCall


def _run(sb: MLSandbox, name: str, **args: str) -> str:
    return sb.call(ToolCall(name, args))


def test_ml_sandbox_imports_numpy_and_torch_cpu_hermetically(tmp_path: Path) -> None:
    assert ML_SANDBOX_PROFILE == "ml_bwrap"
    sb = MLSandbox(tmp_path)

    # Verify schema/file tool interface parity with Sandbox (no calculator/search_docs).
    names = {s["function"]["name"] for s in sb.schemas()}
    assert names == {"read_file", "write_file", "list_files", "run_python"}
    assert not _run(sb, "write_file", path="notes/check.txt", content="ok").startswith("ERROR:")
    assert _run(sb, "read_file", path="notes/check.txt") == "ok"
    assert _run(sb, "list_files") == "notes/check.txt"
    assert sb.invalid(ToolCall("write_file", {"path": "a.txt"})) is not None
    assert sb.invalid(ToolCall("rm_rf", {})) is not None
    assert sb.invalid(ToolCall("read_file", {"path": "notes/check.txt"})) is None

    code = (
        "import numpy as np, torch\n"
        "print(np.arange(4).sum(), torch.cuda.is_available(), torch.ones(2, 2).sum().item())\n"
    )
    out = _run(sb, "run_python", code=code)
    assert out.strip() == "6 False 4.0", out


def test_ml_sandbox_blocks_network_and_host_writes(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "box"
    root.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET", encoding="utf-8")
    sb = MLSandbox(root)

    # Network blocked (both socket connect and DNS lookup).
    net_out = _run(
        sb,
        "run_python",
        code="import socket; socket.create_connection(('127.0.0.1', 80), timeout=1)",
    )
    assert net_out.startswith("ERROR:"), net_out

    # Subprocess spawning blocked.
    for spawn_code in (
        "import subprocess; subprocess.run(['true'])",
        "import os; os.system('true')",
        "import os; os.fork()",
    ):
        assert _run(sb, "run_python", code=spawn_code).startswith("ERROR:"), spawn_code

    # Writes outside root blocked.
    assert _run(sb, "run_python", code="open('/tmp/escape.txt', 'w').write('x')").startswith("ERROR:")
    assert not Path("/tmp/escape.txt").exists()
    assert _run(sb, "run_python", code="open('../escape.txt', 'w').write('x')").startswith("ERROR:")
    assert not (tmp_path / "escape.txt").exists()

    # Reads outside root blocked.
    read_out = _run(sb, "run_python", code=f"print(open({str(secret)!r}).read())")
    assert read_out.startswith("ERROR:") and "TOP-SECRET" not in read_out
    assert _run(sb, "run_python", code="print(open('/etc/passwd').read())").startswith("ERROR:")

    # Host environment stripped and CUDA explicitly hidden.
    monkeypatch.setenv("FARABI_TEST_SECRET", "hunter2")
    env_out = _run(
        sb,
        "run_python",
        code="import os; print(os.environ.get('FARABI_TEST_SECRET'), repr(os.environ.get('CUDA_VISIBLE_DEVICES')))",
    )
    assert env_out.strip() == "None ''", env_out

    # Even if the Python audit hook is neutered, bwrap namespaces still block escape.
    bypass_code = f"""
try:
    open({str(secret)!r})
except PermissionError as e:
    tb = e.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    tb.tb_frame.f_back.f_locals["refuse"].__code__ = (lambda event, detail: None).__code__
for attempt in [
    lambda: print(open({str(secret)!r}).read()),
    lambda: open({str(tmp_path / "written.txt")!r}, "w").write("pwned"),
    lambda: open("/tmp/bwrap_escape.txt", "w").write("pwned"),
]:
    try:
        attempt()
    except OSError as e:
        print("blocked", type(e).__name__)
"""
    bypass_out = _run(sb, "run_python", code=bypass_code)
    assert "TOP-SECRET" not in bypass_out
    assert not (tmp_path / "written.txt").exists()
    assert not Path("/tmp/bwrap_escape.txt").exists()
    assert bypass_out.count("blocked") == 3, bypass_out

    # Refuses cleanly when bwrap is missing.
    monkeypatch.setattr("farabi.eval.ml_workflow.sandbox.shutil.which", lambda _name: None)
    missing_out = _run(sb, "run_python", code="print('ran')")
    assert missing_out.startswith("ERROR:") and "bwrap" in missing_out and "ran" not in missing_out


def test_ml_sandbox_enforces_path_traversal_and_timeout(tmp_path: Path) -> None:
    root = tmp_path / "box"
    root.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("secret", encoding="utf-8")
    os.symlink(secret, root / "link.txt")

    sb = MLSandbox(root, timeout_s=2)
    assert _run(sb, "read_file", path="../secret.txt").startswith("ERROR:")
    assert _run(sb, "write_file", path="../outside.txt", content="x").startswith("ERROR:")
    assert not (tmp_path / "outside.txt").exists()
    assert _run(sb, "read_file", path="link.txt").startswith("ERROR:")
    assert _run(sb, "read_file", path=str(secret)).startswith("ERROR:")
    assert _run(sb, "read_file", path="/etc/passwd").startswith("ERROR:")

    start = time.perf_counter()
    timeout_out = _run(sb, "run_python", code="while True: pass")
    elapsed = time.perf_counter() - start
    assert timeout_out.startswith("ERROR: timeout"), timeout_out
    assert elapsed < 5.0


def test_stdlib_sandbox_keeps_its_resource_and_import_limits(tmp_path: Path) -> None:
    assert PYTHON_MEMORY_BYTES == 512 * 1024**2
    assert PYTHON_TIMEOUT_S == 5
    sb = Sandbox(tmp_path, evaluating=True)
    limits = sb.run_python(
        "import resource as r, importlib.util as u\n"
        "print(r.getrlimit(r.RLIMIT_AS)[0], r.getrlimit(r.RLIMIT_NPROC)[0])\n"
        "print(u.find_spec('torch'), u.find_spec('numpy'))"
    )
    assert limits.splitlines() == [f"{PYTHON_MEMORY_BYTES} 0", "None None"]
