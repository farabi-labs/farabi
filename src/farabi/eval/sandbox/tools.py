"""The sandbox a model works in: files under one root, a calculator, Python, document search.

Security properties (each has a test in tests/eval/sandbox/test_tools.py):
- File tools resolve every path (following symlinks) and refuse anything outside the root,
  and any absolute path.
- The calculator parses with `ast` and evaluates only numeric literals and arithmetic
  operators; powers whose result would exceed MAX_BITS are refused before computing.
- run_python runs in a fresh subprocess inside bubblewrap (`bwrap`), which is the boundary:
  new user, mount, pid, network, ipc, uts and cgroup namespaces; a filesystem holding only the
  root (read-write), the Python installation (standard library only, no venv) and /usr
  (read-only) and a minimal /dev; no network.
  Without a working bwrap it refuses to run anything. Inside: the root as working directory, a
  5 s wall-clock timeout (the whole process group is killed), a 512 MiB address-space cap, a
  CPU-time cap, a file-size cap, no child processes (RLIMIT_NPROC=0, set by the prelude because
  bwrap itself must fork) and an empty environment. An audit hook in the child also refuses file
  access outside the root, process spawning, sockets and ctypes, so naive attempts get a clear
  error. The hook alone can be switched off by code that reaches its frame (a refusal's
  traceback leads there); the namespaces still hold when it is.
- Every tool result is cut to OUTPUT_LIMIT characters; call() never raises on model input.
"""

import ast
import math
import operator
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from farabi.eval.types import ToolCall

OUTPUT_LIMIT = 4000
PYTHON_TIMEOUT_S = 5
PYTHON_MEMORY_BYTES = 512 * 1024**2
PYTHON_FILE_BYTES = 10 * 1024**2
MAX_EXPRESSION_CHARS = 500
MAX_BITS = 4096

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_TOOLS = {  # name -> (description, {argument: description})
    "calculator": ("Evaluate an arithmetic expression (numbers, + - * / // % ** and parentheses).",
                   {"expression": "The expression, for example 2*(3+4)."}),
    "read_file": ("Read a text file in the working directory.", {"path": "Relative path of the file."}),
    "write_file": ("Write a text file in the working directory, replacing it if it exists.",
                   {"path": "Relative path of the file.", "content": "The full new content."}),
    "list_files": ("List every file in the working directory.", {}),
    "run_python": ("Run a Python program in the working directory and return what it prints.",
                   {"code": "The Python source code."}),
    "search_docs": ("Search the document collection and return the best matching documents.",
                    {"query": "Words to search for."}),
}

# Runs inside the child before the model's code, which it reads from stdin.
_PRELUDE = r"""
import os, resource, sys

resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))

def _install():
    root = os.path.realpath(os.getcwd())
    lib = tuple({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix)})
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    blocked = frozenset({
        "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "os.kill", "os.killpg",
        "subprocess.Popen", "pty.spawn", "socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg",
        "ctypes.dlopen", "ctypes.dlsym", "gc.get_objects", "gc.get_referrers", "gc.get_referents", "os.chroot",
    })
    mutating = frozenset({
        "os.remove", "os.rmdir", "os.rename", "os.mkdir", "os.symlink", "os.link", "os.chmod", "os.chown",
        "os.truncate", "os.utime", "os.chdir", "shutil.rmtree", "os.setxattr", "os.removexattr",
    })

    def under(path, roots):
        p = os.path.realpath(os.fsdecode(path))
        return any(p == r or p.startswith(r + os.sep) for r in roots)

    def refuse(event, detail):
        raise PermissionError(f"sandbox refused {event}: {detail}")

    def hook(event, args):
        if event in blocked:
            refuse(event, "not allowed")
        if event == "open":
            path, _, flags = args
            if isinstance(path, int) or under(path, (root,)):
                return
            if (flags or 0) & write_flags or not under(path, lib) or os.path.isdir(path):
                refuse(event, path)
        elif event in ("os.listdir", "os.scandir"):
            path = args[0]
            if path is not None and not isinstance(path, int) and not under(path, (root,) + lib):
                refuse(event, path)
        elif event in mutating:
            for a in args:
                if isinstance(a, (str, bytes, os.PathLike)) and not under(a, (root,)):
                    refuse(event, a)

    sys.addaudithook(hook)

_source = sys.stdin.read()
sys.stdin = open(os.devnull)
_install()
del _install
print("farabi-ready", flush=True)
exec(compile(_source, "<sandbox>", "exec"), {"__name__": "__main__", "__builtins__": __builtins__})
"""


class SandboxUnavailable(RuntimeError):
    """The isolated interpreter could not start during evaluation."""


class _Refused(Exception):
    """A tool refused its input; the message goes back to the model after `ERROR: `."""


class Sandbox:
    def __init__(self, root: Path, *, evaluating: bool = False) -> None:
        self.evaluating = evaluating
        self.search_hits: set[str] = set()
        root.mkdir(parents=True, exist_ok=True)
        self.root = root.resolve()
        self.docs: dict[str, str] = {}  # title -> text, searched by search_docs; set by a task's setup

    @staticmethod
    def schemas() -> list[dict]:
        """The tools in the JSON-schema form chat templates take as `tools=`."""
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": {a: {"type": "string", "description": d} for a, d in args.items()},
                        "required": list(args),
                    },
                },
            }
            for name, (desc, args) in _TOOLS.items()
        ]

    def invalid(self, call: ToolCall) -> str | None:
        """Why this call does not fit the tool schemas (unknown tool, missing, extra or non-string
        argument), as an `ERROR:` string; None when it fits. Such a call is a malformed call."""
        if call.name not in _TOOLS:
            return f"ERROR: unknown tool {call.name!r}; tools are {', '.join(_TOOLS)}"
        expected = set(_TOOLS[call.name][1])
        missing, extra = expected - set(call.arguments), set(call.arguments) - expected
        if missing or extra:
            return f"ERROR: bad arguments for {call.name}: missing {sorted(missing)}, unexpected {sorted(extra)}"
        for key, value in call.arguments.items():
            if not isinstance(value, str):
                return f"ERROR: bad arguments for {call.name}: {key!r} must be a string"
        return None

    def call(self, call: ToolCall) -> str:
        """Run one tool call. Every failure comes back as a string starting `ERROR:`."""
        out = self.invalid(call)
        if out is None:
            try:
                out = getattr(self, call.name)(**call.arguments)
            except SandboxUnavailable:
                raise
            except _Refused as e:
                out = f"ERROR: {e}"
            except Exception as e:  # bad model input must never crash the run
                if self.evaluating and call.name == "run_python":
                    raise SandboxUnavailable(f"bwrap execution failed: {e}") from e
                out = f"ERROR: {type(e).__name__}: {e}"
        return out[:OUTPUT_LIMIT]

    def _path(self, path: str) -> Path:
        if not path:
            raise _Refused("empty path")
        if Path(path).is_absolute():
            raise _Refused("absolute paths are not allowed; use a path relative to the working directory")
        full = (self.root / path).resolve()
        if not full.is_relative_to(self.root):
            raise _Refused("path is outside the working directory")
        return full

    def calculator(self, expression: str) -> str:
        if len(expression) > MAX_EXPRESSION_CHARS:
            raise _Refused(f"expression longer than {MAX_EXPRESSION_CHARS} characters")
        try:
            tree = ast.parse(expression.strip(), mode="eval")
        except SyntaxError:
            raise _Refused("not an arithmetic expression") from None
        value = _arith(tree.body)
        if isinstance(value, float):
            if not math.isfinite(value):
                raise _Refused("result is not a finite number")
            return f"{value:.15g}"
        return str(value)

    def read_file(self, path: str) -> str:
        full = self._path(path)
        if not full.is_file():
            raise _Refused(f"no such file: {path}")
        with open(full, encoding="utf-8", errors="replace") as f:
            return f.read(OUTPUT_LIMIT + 1)

    def write_file(self, path: str, content: str) -> str:
        full = self._path(path)
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} characters to {path}"

    def list_files(self) -> str:
        found = []
        for d, _, names in os.walk(self.root):
            found += [str((Path(d) / n).relative_to(self.root)) for n in names]
        return "\n".join(sorted(found)) or "(no files)"

    def search_docs(self, query: str) -> str:
        words = set(_words(query))
        if not words:
            raise _Refused("empty query")
        scored = [(len(words & set(_words(t + " " + x))), t) for t, x in self.docs.items()]
        hits = sorted((-s, t) for s, t in scored if s > 0)[:3]
        self.search_hits.update(t for _, t in hits)
        if not hits:
            return "no matching documents"
        return "\n\n".join(f"[{t}]\n{self.docs[t]}" for _, t in hits)

    def run_python(self, code: str) -> str:
        bwrap = shutil.which("bwrap")
        if bwrap is None:
            if self.evaluating:
                raise SandboxUnavailable("bwrap unavailable")
            return "ERROR: run_python needs bubblewrap (bwrap) installed to confine the program"
        python = os.path.realpath(sys.executable)  # the real install, not a venv link to it
        jail = [bwrap, "--unshare-all", "--die-with-parent", "--dev", "/dev"]
        for path in sorted({"/usr", os.path.realpath(sys.base_prefix)}):
            jail += ["--ro-bind", path, path]
        for link in ("bin", "lib", "lib64"):
            if os.path.islink(f"/{link}"):
                jail += ["--symlink", os.readlink(f"/{link}"), f"/{link}"]
            elif os.path.isdir(f"/{link}"):
                jail += ["--ro-bind", f"/{link}", f"/{link}"]
        jail += ["--bind", str(self.root), str(self.root), "--remount-ro", "/", "--chdir", str(self.root)]
        with tempfile.TemporaryFile() as out:
            proc = subprocess.Popen(
                [*jail, python, "-I", "-B", "-c", _PRELUDE],
                cwd=self.root,
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=subprocess.STDOUT,
                env={"PATH": os.defpath, "HOME": str(self.root), "LC_ALL": "C.UTF-8",
                     "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                start_new_session=True,
                preexec_fn=_limit_child,
            )
            try:
                proc.communicate(code.encode("utf-8", errors="replace"), timeout=PYTHON_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                out.seek(0)
                if self.evaluating and out.readline(64) != b"farabi-ready\n":
                    raise SandboxUnavailable("bwrap interpreter startup timed out")
                return f"ERROR: timeout after {PYTHON_TIMEOUT_S} s"
            out.seek(0)
            text = out.read(OUTPUT_LIMIT * 4).decode("utf-8", errors="replace")
        ready = "farabi-ready\n"
        if self.evaluating and not text.startswith(ready):
            raise SandboxUnavailable(f"bwrap interpreter startup failed: {text[:1000]}")
        text = text.removeprefix(ready)
        if proc.returncode < 0:
            return f"ERROR: killed by {signal.Signals(-proc.returncode).name}\n{text}"
        if proc.returncode > 0:
            return f"ERROR: exit code {proc.returncode}\n{text}"
        return text or "(no output)"


def _limit_child() -> None:
    """Runs in the child between fork and exec."""
    resource.setrlimit(resource.RLIMIT_AS, (PYTHON_MEMORY_BYTES, PYTHON_MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (PYTHON_TIMEOUT_S + 1, PYTHON_TIMEOUT_S + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (PYTHON_FILE_BYTES, PYTHON_FILE_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _arith(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_arith(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _arith(node.left), _arith(node.right)
        if isinstance(node.op, ast.Pow) and abs(left) > 1 and abs(right) * math.log2(abs(left)) > MAX_BITS:
            raise _Refused("result too large")
        value = _BINARY[type(node.op)](left, right)
        if type(value) not in (int, float):  # e.g. a complex number from (-8) ** 0.5
            raise _Refused("result is not a real number")
        if isinstance(value, int) and value.bit_length() > MAX_BITS:
            raise _Refused("result too large")
        return value
    raise _Refused("only numbers and arithmetic operators are allowed")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
