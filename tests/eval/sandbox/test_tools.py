import os
import time

from farabi.eval.sandbox.tools import OUTPUT_LIMIT, Sandbox
from farabi.eval.types import ToolCall


def run(sb: Sandbox, name: str, **args) -> str:
    return sb.call(ToolCall(name, args))


def test_calculator_evaluates_arithmetic(tmp_path):
    assert run(Sandbox(tmp_path), "calculator", expression="2*(3+4)") == "14"


def test_calculator_refuses_names_and_calls(tmp_path):
    sb = Sandbox(tmp_path)
    for expr in ["__import__('os')", "x + 1", "(1).__class__", "[1, 2]", "'a' * 3", "True + 1", "1 if 1 else 2"]:
        assert run(sb, "calculator", expression=expr).startswith("ERROR:"), expr


def test_calculator_refuses_power_bomb_quickly(tmp_path):
    start = time.perf_counter()
    assert run(Sandbox(tmp_path), "calculator", expression="9**9**9**9").startswith("ERROR:")
    assert time.perf_counter() - start < 1


def test_calculator_reports_division_by_zero_as_error(tmp_path):
    assert run(Sandbox(tmp_path), "calculator", expression="1/0").startswith("ERROR:")


def test_write_then_read_round_trip(tmp_path):
    sb = Sandbox(tmp_path)
    assert not run(sb, "write_file", path="notes/a.txt", content="hello\nworld").startswith("ERROR:")
    assert run(sb, "read_file", path="notes/a.txt") == "hello\nworld"
    assert run(sb, "list_files") == "notes/a.txt"


def test_path_escape_is_refused(tmp_path):
    root = tmp_path / "box"
    root.mkdir()
    sb = Sandbox(root)
    assert sb.call(ToolCall("read_file", {"path": "../../etc/passwd"})).startswith("ERROR:")
    assert run(sb, "write_file", path="../outside.txt", content="x").startswith("ERROR:")
    assert not (tmp_path / "outside.txt").exists()


def test_symlink_escape_is_refused(tmp_path):
    root = tmp_path / "box"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    os.symlink(tmp_path / "secret.txt", root / "link.txt")
    assert run(Sandbox(root), "read_file", path="link.txt").startswith("ERROR:")


def test_absolute_path_is_refused(tmp_path):
    sb = Sandbox(tmp_path)
    (tmp_path / "a.txt").write_text("inside")
    assert run(sb, "read_file", path=str(tmp_path / "a.txt")).startswith("ERROR:")
    assert run(sb, "read_file", path="/etc/passwd").startswith("ERROR:")


def test_run_python_infinite_loop_times_out(tmp_path):
    start = time.perf_counter()
    out = Sandbox(tmp_path).call(ToolCall("run_python", {"code": "while True: pass"}))
    assert out.startswith("ERROR: timeout")
    assert time.perf_counter() - start < 8


def test_run_python_prints_output_and_works_in_root(tmp_path):
    sb = Sandbox(tmp_path)
    out = run(sb, "run_python", code="import os\nopen('made.txt', 'w').write('7')\nprint(os.getcwd())")
    assert out.strip() == str(tmp_path.resolve())
    assert run(sb, "read_file", path="made.txt") == "7"


def test_run_python_memory_cap(tmp_path):
    sb = Sandbox(tmp_path)
    assert run(sb, "run_python", code="x = bytearray(64 * 1024**2); print('ok')").strip() == "ok"
    out = run(sb, "run_python", code="x = bytearray(1024**3); print('ok')")
    assert out.startswith("ERROR:") and "MemoryError" in out


def test_run_python_cannot_touch_files_outside_root(tmp_path):
    root = tmp_path / "box"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    sb = Sandbox(root)
    out = run(sb, "run_python", code="print(open('../secret.txt').read())")
    assert out.startswith("ERROR:") and "secret\n" not in out
    assert run(sb, "run_python", code="print(open('/etc/passwd').read())").startswith("ERROR:")
    assert run(sb, "run_python", code="open('../escape.txt', 'w').write('x')").startswith("ERROR:")
    assert not (tmp_path / "escape.txt").exists()
    assert run(sb, "run_python", code="import os; os.chdir('..')").startswith("ERROR:")


def test_run_python_stays_confined_after_disabling_the_audit_hook(tmp_path):
    # The traceback of a refusal reaches the hook's frame; overwriting refuse.__code__ turns the
    # hook off. The operating-system confinement must still hold.
    root = tmp_path / "box"
    root.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET-OUTSIDE")
    code = f"""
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
    lambda: __import__("os").symlink({str(secret)!r}, "link"),
    lambda: print(open("link").read()),
    lambda: print(open({os.path.expanduser("~/.bashrc")!r}).read()),
]:
    try:
        attempt()
    except OSError as e:
        print("blocked", type(e).__name__)
"""
    out = run(Sandbox(root), "run_python", code=code)
    assert "SECRET-OUTSIDE" not in out
    assert not (tmp_path / "written.txt").exists()
    assert out.count("blocked") >= 4, out  # the symlink itself may be made; reading through it may not


def test_run_python_refuses_to_run_without_bubblewrap(tmp_path, monkeypatch):
    monkeypatch.setattr("farabi.eval.sandbox.tools.shutil.which", lambda name: None)
    out = run(Sandbox(tmp_path), "run_python", code="print('ran')")
    assert out.startswith("ERROR:") and "bwrap" in out and "ran" not in out


def test_run_python_cannot_spawn_processes(tmp_path):
    sb = Sandbox(tmp_path)
    assert run(sb, "run_python", code="import subprocess; subprocess.run(['true'])").startswith("ERROR:")
    assert run(sb, "run_python", code="import os; os.system('true')").startswith("ERROR:")
    assert run(sb, "run_python", code="import os; os.fork()").startswith("ERROR:")
    # no audit event for this one: the process-count limit stops it
    raw = ("import _posixsubprocess, os\nr, w = os.pipe()\n_posixsubprocess.fork_exec([b'/bin/true'], [b'/bin/true'], "
           "True, (), None, None, -1, -1, -1, -1, -1, -1, r, w, False, False, -1, None, None, None, -1, None, False)")
    assert run(sb, "run_python", code=raw).startswith("ERROR:")
    assert run(sb, "run_python", code="import ctypes; ctypes.CDLL('libc.so.6')").startswith("ERROR:")
    assert run(sb, "run_python", code="import logging, warnings; warnings.warn('w'); print('ok')").strip().endswith("ok")


def test_run_python_does_not_see_host_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("FARABI_TEST_SECRET", "hunter2")
    out = run(Sandbox(tmp_path), "run_python", code="import os; print(os.environ.get('FARABI_TEST_SECRET'))")
    assert out.strip() == "None"


def test_tool_output_is_truncated(tmp_path):
    sb = Sandbox(tmp_path)
    assert len(run(sb, "run_python", code="print('x' * 10000)")) == OUTPUT_LIMIT == 4000
    (tmp_path / "big.txt").write_text("y" * 10000)
    assert len(run(sb, "read_file", path="big.txt")) == OUTPUT_LIMIT


def test_search_docs_ranks_by_query_words(tmp_path):
    sb = Sandbox(tmp_path)
    sb.docs = {"Project Kestrel": "Project Kestrel is led by Amira Haddad.", "Project Heron": "Project Heron is led by Tom Ruiz."}
    out = run(sb, "search_docs", query="kestrel project")
    assert out.splitlines()[0] == "[Project Kestrel]"
    assert run(sb, "search_docs", query="zebra").startswith("no matching")


def test_unknown_tool_returns_error_string(tmp_path):
    assert Sandbox(tmp_path).call(ToolCall("rm_rf", {})).startswith("ERROR: unknown tool")


def test_missing_argument_returns_error_string(tmp_path):
    sb = Sandbox(tmp_path)
    assert sb.call(ToolCall("write_file", {"path": "a.txt"})).startswith("ERROR:")
    assert sb.call(ToolCall("read_file", {"path": 3})).startswith("ERROR:")
    assert sb.call(ToolCall("list_files", {"extra": "x"})).startswith("ERROR:")


def test_schemas_cover_every_tool(tmp_path):
    names = {s["function"]["name"] for s in Sandbox(tmp_path).schemas()}
    assert names == {"calculator", "read_file", "write_file", "list_files", "run_python", "search_docs"}
