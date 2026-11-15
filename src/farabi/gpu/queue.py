"""The single GPU slot: one job at a time, enforced by an flock on one file.

The kernel releases an flock when the holding process dies, so a killed job never
leaves the slot stuck.
"""

import fcntl
import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

DEFAULT_LOCK = Path.home() / ".farabi" / "gpu.lock"
POLL_S = 0.05

# Lock files held, keyed by (pid, thread id, path). A nested gpu_slot on the same file
# in the same thread (for example run_eval inside a gpu-marked test that conftest
# already wrapped) would otherwise wait on itself forever, because flock treats each
# open() separately. Another thread, or a child forked while the slot is held, has a
# different key, so it opens its own fd and waits on the flock like any other job.
_held: set[tuple[int, int, Path]] = set()


class GpuSlotTimeout(TimeoutError):
    pass


@contextmanager
def gpu_slot(job: str, timeout_s: float | None = None, lock_path: Path = DEFAULT_LOCK) -> Iterator[None]:
    """Block until the GPU slot is free, hold it for the body, then release it."""
    path = Path(lock_path).resolve()
    key = (os.getpid(), threading.get_ident(), path)
    if key in _held:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        _acquire(fd, job, path, timeout_s)
        _held.add(key)
        try:
            os.ftruncate(fd, 0)
            os.pwrite(fd, json.dumps({"job": job, "pid": os.getpid(), "started": time.time()}).encode(), 0)
            yield
        finally:
            _held.discard(key)
            os.ftruncate(fd, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _acquire(fd: int, job: str, path: Path, timeout_s: float | None) -> None:
    if timeout_s is None:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise GpuSlotTimeout(f"{job}: GPU slot {path} still held after {timeout_s} s") from None
            time.sleep(POLL_S)


def current_holder(lock_path: Path = DEFAULT_LOCK) -> dict | None:
    """The holder's {"job", "pid", "started"}, or None if the slot is free."""
    path = Path(lock_path)
    if not path.exists():
        return None
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            text = os.pread(fd, 4096, 0).decode()
            # Empty or partial only in the instant between a holder's flock and its write.
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return None
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)
