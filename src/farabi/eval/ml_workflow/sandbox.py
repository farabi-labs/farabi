"""Separate `ml_bwrap` sandbox profile allowing CPU-only NumPy and PyTorch.

Unlike the strict stdlib `farabi.eval.sandbox.tools.Sandbox` (which stays untouched at
512 MiB `RLIMIT_AS`, `RLIMIT_NPROC=0`, 5 s timeout, and blocks `ctypes.dlopen`), `MLSandbox`
binds the active virtualenv read-only so CPU NumPy/PyTorch imports and autograd work inside
bubblewrap (`bwrap`) without weakening the stdlib profile.

Measured host floor (WSL2, Python 3.12, torch 2.15.0+cu134, numpy, `CUDA_VISIBLE_DEVICES=""`):
- `RLIMIT_AS`: `2.5 GiB` fails mapping `libtorch_cpu.so`; `3.0 GiB` hits `std::bad_alloc`;
  `3.5 GiB` succeeds (`VmPeak` ~3,410,108 kB ≈ 3.25 GiB, `VmRSS` ~580,920 kB ≈ 567 MiB).
  Default `memory_bytes = 4 * 1024**3` (4 GiB) leaves ~750 MiB headroom.
- `RLIMIT_NPROC`: `1..2` emits autograd thread warnings; `4` runs cleanly with zero stderr.
  Default `max_procs = 32` allows thread creation cleanly while capping runaway spawns.
- Private `--proc /proc` inside `--unshare-all` (fresh PID namespace) avoids libcpuinfo / CUDA
  init warnings while exposing no host processes.

Security properties:
- File tools (`read_file`, `write_file`, `list_files`) resolve symlinks and refuse absolute
  paths and anything outside `self.root`.
- `run_python` runs inside `bwrap --unshare-all --die-with-parent --dev /dev --proc /proc` with
  read-only binds for `/usr`, `sys.base_prefix`, and `sys.prefix` (venv site-packages), a
  read-write bind for `self.root` only, `--remount-ro /`, and `--chdir <root>`.
- Sanitized environment holds ONLY `PATH`, `HOME`, `TMPDIR`, `LC_ALL`,
  `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1`, and `TORCH_NUM_THREADS=1`.
- An audit hook blocks sockets, subprocess spawning, and writes/mutations outside `self.root`,
  while allowing `ctypes.dlopen`/`ctypes.dlsym` for NumPy/PyTorch shared libraries. Even if
  the audit hook is disabled in-process, `bwrap` namespaces remain the hard boundary.
- Without `bwrap`, `run_python` refuses cleanly.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import shutil
import signal
import site
import subprocess
import sys
import tempfile

from farabi.eval.types import ToolCall

ML_SANDBOX_PROFILE = "ml_bwrap"
OUTPUT_LIMIT = 4000
DEFAULT_TIMEOUT_S = 30
DEFAULT_MEMORY_BYTES = 4 * 1024**3
DEFAULT_FILE_BYTES = 50 * 1024**2
DEFAULT_MAX_PROCS = 32

_TOOLS: dict[str, tuple[str, dict[str, str]]] = {
    "read_file": (
        "Read a text file in the working directory.",
        {"path": "Relative path of the file."},
    ),
    "write_file": (
        "Write a text file in the working directory, replacing it if it exists.",
        {"path": "Relative path of the file.", "content": "The full new content."},
    ),
    "list_files": (
        "List every file in the working directory.",
        {},
    ),
    "run_python": (
        "Run a CPU-only Python program (NumPy and PyTorch available) in the working directory "
        "and return what it prints.",
        {"code": "The Python source code."},
    ),
}

_PRELUDE_TEMPLATE = r"""
import json, os, resource, sys

_CFG = json.loads(__CFG_JSON__)
sys.path[:0] = _CFG["site_packages"]
resource.setrlimit(resource.RLIMIT_NPROC, (_CFG["max_procs"], _CFG["max_procs"]))

def _install():
    root = os.path.realpath(os.getcwd())
    lib = tuple({
        os.path.realpath(p)
        for p in (
            "/usr",
            sys.prefix,
            sys.base_prefix,
            sys.exec_prefix,
            sys.base_exec_prefix,
            *_CFG["ro_roots"],
        )
    })
    self_proc = f"/proc/{os.getpid()}"
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    blocked = frozenset({
        "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
        "os.kill", "os.killpg", "subprocess.Popen", "pty.spawn",
        "socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
        "gc.get_objects", "gc.get_referrers", "gc.get_referents", "os.chroot",
    })
    mutating = frozenset({
        "os.remove", "os.rmdir", "os.rename", "os.mkdir", "os.symlink", "os.link",
        "os.chmod", "os.chown", "os.truncate", "os.utime", "os.chdir",
        "shutil.rmtree", "os.setxattr", "os.removexattr",
    })

    def under(path, roots):
        p = os.path.realpath(os.fsdecode(path))
        return any(p == r or p.startswith(r + os.sep) for r in roots)

    def refuse(event, detail):
        raise PermissionError(f"ml_bwrap sandbox refused {event}: {detail}")

    def hook(event, args):
        if event in blocked:
            refuse(event, "not allowed")
        if event == "open":
            path, _, flags = args
            if isinstance(path, int):
                return
            decoded = os.fsdecode(path)
            if decoded == "/dev/null":
                return
            if under(path, (root,)):
                return
            is_write = bool((flags or 0) & write_flags)
            if not is_write and (under(path, (self_proc,)) or decoded == "/proc/cpuinfo"):
                return
            if is_write or not under(path, lib) or os.path.isdir(path):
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
del _install, _CFG
print("FARABI_READY", flush=True)
exec(compile(_source, "<ml_sandbox>", "exec"), {"__name__": "__main__", "__builtins__": __builtins__})
"""


class _Refused(Exception):
    """A tool refused its input; the message goes back as `ERROR: ...`."""


def _make_limiter(memory_bytes: int, timeout_s: int, file_bytes: int):
    """Build a ``preexec_fn`` enforcing RLIMIT_AS, RLIMIT_CPU, RLIMIT_FSIZE, and RLIMIT_CORE."""

    def _limit_child() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (timeout_s + 1, timeout_s + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return _limit_child


def _site_packages() -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    candidates: list[str] = []
    if hasattr(site, "getsitepackages"):
        candidates.extend(site.getsitepackages())
    venv_prefix = os.path.realpath(sys.prefix)
    for entry in sys.path:
        if entry and os.path.realpath(entry).startswith(venv_prefix):
            candidates.append(entry)
    for cand in candidates:
        real = os.path.realpath(cand)
        if os.path.isdir(real) and real not in seen:
            seen.add(real)
            paths.append(real)
    return paths


class SandboxUnavailable(RuntimeError):
    """The sandbox failed before submitted code could execute."""


class MLSandbox:
    """CPU-only `ml_bwrap` sandbox mirroring the public interface of `Sandbox`."""

    profile: str = ML_SANDBOX_PROFILE

    def __init__(
        self,
        root: Path,
        *,
        strict_startup: bool = False,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        memory_bytes: int = DEFAULT_MEMORY_BYTES,
        file_bytes: int = DEFAULT_FILE_BYTES,
        max_procs: int = DEFAULT_MAX_PROCS,
    ) -> None:
        if timeout_s < 1:
            raise ValueError(f"timeout_s must be >= 1, got {timeout_s!r}")
        if memory_bytes < 1:
            raise ValueError(f"memory_bytes must be >= 1, got {memory_bytes!r}")
        if file_bytes < 1:
            raise ValueError(f"file_bytes must be >= 1, got {file_bytes!r}")
        if max_procs < 0:
            raise ValueError(f"max_procs must be >= 0, got {max_procs!r}")
        root.mkdir(parents=True, exist_ok=True)
        self.root = root.resolve()
        self.strict_startup = strict_startup
        self.timeout_s = timeout_s
        self.memory_bytes = memory_bytes
        self.file_bytes = file_bytes
        self.max_procs = max_procs

    @staticmethod
    def schemas() -> list[dict]:
        """Return tool definitions in JSON-schema form compatible with chat templates."""
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            arg: {"type": "string", "description": arg_desc}
                            for arg, arg_desc in args.items()
                        },
                        "required": list(args),
                    },
                },
            }
            for name, (desc, args) in _TOOLS.items()
        ]

    def invalid(self, call: ToolCall) -> str | None:
        """Return an `ERROR:` reason if `call` violates tool schemas, else None."""
        if call.name not in _TOOLS:
            return f"ERROR: unknown tool {call.name!r}; tools are {', '.join(_TOOLS)}"
        expected = set(_TOOLS[call.name][1])
        missing, extra = expected - set(call.arguments), set(call.arguments) - expected
        if missing or extra:
            return (
                f"ERROR: bad arguments for {call.name}: "
                f"missing {sorted(missing)}, unexpected {sorted(extra)}"
            )
        for key, value in call.arguments.items():
            if not isinstance(value, str):
                return f"ERROR: bad arguments for {call.name}: {key!r} must be a string"
        return None

    def call(self, call: ToolCall) -> str:
        """Run one tool call; failures come back as `ERROR:` strings truncated to OUTPUT_LIMIT."""
        out = self.invalid(call)
        if out is None:
            try:
                out = getattr(self, call.name)(**call.arguments)
            except _Refused as exc:
                out = f"ERROR: {exc}"
            except SandboxUnavailable:
                raise
            except Exception as exc:
                out = f"ERROR: {type(exc).__name__}: {exc}"
        return out[:OUTPUT_LIMIT]

    def _path(self, path: str) -> Path:
        if not path:
            raise _Refused("empty path")
        if Path(path).is_absolute():
            raise _Refused(
                "absolute paths are not allowed; use a path relative to the working directory"
            )
        full = (self.root / path).resolve()
        if not full.is_relative_to(self.root):
            raise _Refused("path is outside the working directory")
        return full

    def read_file(self, path: str) -> str:
        full = self._path(path)
        if not full.is_file():
            raise _Refused(f"no such file: {path}")
        with open(full, encoding="utf-8", errors="replace") as handle:
            return handle.read(OUTPUT_LIMIT + 1)

    def write_file(self, path: str, content: str) -> str:
        full = self._path(path)
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} characters to {path}"

    def list_files(self) -> str:
        found: list[str] = []
        for dirpath, _, names in os.walk(self.root):
            found.extend(str((Path(dirpath) / name).relative_to(self.root)) for name in names)
        return "\n".join(sorted(found)) or "(no files)"

    def run_python(self, code: str) -> str:
        try:
            return self._execute(code)
        except (OSError, subprocess.SubprocessError, SandboxUnavailable) as exc:
            if self.strict_startup:
                raise SandboxUnavailable(str(exc)) from exc
            return f"ERROR: {exc}"

    def _execute(self, code: str) -> str:
        bwrap = shutil.which("bwrap")
        if bwrap is None:
            raise SandboxUnavailable("run_python needs bubblewrap (bwrap) installed to confine the program")
        python = os.path.realpath(sys.executable)
        base_prefix = os.path.realpath(sys.base_prefix)
        venv_prefix = os.path.realpath(sys.prefix)
        ro_roots = sorted({"/usr", base_prefix, venv_prefix})
        site_packages = _site_packages()

        jail = [bwrap, "--unshare-all", "--die-with-parent", "--dev", "/dev", "--proc", "/proc"]
        for path in ro_roots:
            jail += ["--ro-bind", path, path]
        for link in ("bin", "lib", "lib64"):
            if os.path.islink(f"/{link}"):
                jail += ["--symlink", os.readlink(f"/{link}"), f"/{link}"]
            elif os.path.isdir(f"/{link}"):
                jail += ["--ro-bind", f"/{link}", f"/{link}"]
        jail += [
            "--bind",
            str(self.root),
            str(self.root),
            "--remount-ro",
            "/",
            "--chdir",
            str(self.root),
        ]

        cfg_json = json.dumps(
            {
                "site_packages": site_packages,
                "ro_roots": ro_roots,
                "max_procs": self.max_procs,
            }
        )
        prelude = _PRELUDE_TEMPLATE.replace("__CFG_JSON__", repr(cfg_json))
        env = {
            "PATH": os.defpath,
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "LC_ALL": "C.UTF-8",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
        }

        with tempfile.TemporaryFile() as out:
            proc = subprocess.Popen(
                [*jail, python, "-I", "-B", "-c", prelude],
                cwd=self.root,
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
                preexec_fn=_make_limiter(self.memory_bytes, self.timeout_s, self.file_bytes),
            )
            try:
                proc.communicate(
                    code.encode("utf-8", errors="replace"),
                    timeout=self.timeout_s,
                )
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                out.seek(0)
                if out.readline(64) != b"FARABI_READY\n":
                    raise SandboxUnavailable("ml_bwrap startup timed out")
                return f"ERROR: timeout after {self.timeout_s} s"
            out.seek(0)
            if out.readline(64) != b"FARABI_READY\n":
                out.seek(0)
                raise SandboxUnavailable("ml_bwrap startup failed: " + out.read(1000).decode(errors="replace"))
            text = out.read(OUTPUT_LIMIT * 4).decode("utf-8", errors="replace")

        if proc.returncode < 0:
            return f"ERROR: killed by {signal.Signals(-proc.returncode).name}\n{text}"
        if proc.returncode > 0:
            return f"ERROR: exit code {proc.returncode}\n{text}"
        return text or "(no output)"
