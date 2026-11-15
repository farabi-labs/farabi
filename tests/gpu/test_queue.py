import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from farabi.gpu.queue import GpuSlotTimeout, current_holder, gpu_slot

# A child process that takes the slot, touches `entered`, holds for `hold` seconds,
# and writes its enter/exit times to `times` (exit time is taken before release).
HOLDER = """
import sys, time
from pathlib import Path
from farabi.gpu.queue import gpu_slot
lock, job, entered, hold, times = sys.argv[1:6]
with gpu_slot(job, lock_path=Path(lock)):
    t_enter = time.time()
    Path(entered).touch()
    time.sleep(float(hold))
    t_exit = time.time()
Path(times).write_text(f"{t_enter} {t_exit}")
"""


def start_holder(tmp_path, name, hold):
    entered = tmp_path / f"{name}.entered"
    times = tmp_path / f"{name}.times"
    proc = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(tmp_path / "gpu.lock"), name, str(entered), str(hold), str(times)]
    )
    return proc, entered, times


def wait_for(path, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() > deadline:
            pytest.fail(f"{path.name} never appeared")
        time.sleep(0.01)


def test_second_job_waits_for_first(tmp_path):
    a, a_entered, a_times = start_holder(tmp_path, "A", 1.0)
    wait_for(a_entered)
    time.sleep(0.1)
    b, _, b_times = start_holder(tmp_path, "B", 0.0)
    assert a.wait(timeout=15) == 0
    assert b.wait(timeout=15) == 0
    _, a_exit = map(float, a_times.read_text().split())
    b_enter, _ = map(float, b_times.read_text().split())
    assert b_enter >= a_exit


def test_timeout_raises(tmp_path):
    a, a_entered, _ = start_holder(tmp_path, "A", 30.0)
    try:
        wait_for(a_entered)
        t0 = time.monotonic()
        with pytest.raises(GpuSlotTimeout):
            with gpu_slot("B", timeout_s=0.2, lock_path=tmp_path / "gpu.lock"):
                pytest.fail("B entered while A held the slot")
        assert time.monotonic() - t0 < 2.0
    finally:
        a.kill()
        a.wait()


def test_slot_is_released_when_holder_is_killed(tmp_path):
    a, a_entered, _ = start_holder(tmp_path, "A", 60.0)
    wait_for(a_entered)
    os.kill(a.pid, signal.SIGKILL)
    a.wait()
    t0 = time.monotonic()
    with gpu_slot("B", timeout_s=1.0, lock_path=tmp_path / "gpu.lock"):
        assert time.monotonic() - t0 < 1.0
        assert current_holder(tmp_path / "gpu.lock")["job"] == "B"


def test_current_holder_reports_job_name(tmp_path):
    lock = tmp_path / "gpu.lock"
    with gpu_slot("probe-7", lock_path=lock):
        holder = current_holder(lock)
        assert holder["job"] == "probe-7"
        assert holder["pid"] == os.getpid()
        assert isinstance(holder["started"], float)
    assert current_holder(lock) is None


def test_nested_slot_in_same_process_does_not_deadlock(tmp_path):
    # a gpu-marked test (already inside the conftest slot) that calls code which takes
    # the slot again must not wait on itself
    lock = tmp_path / "gpu.lock"
    with gpu_slot("outer", lock_path=lock):
        with gpu_slot("inner", timeout_s=0.5, lock_path=lock):
            assert current_holder(lock)["job"] == "outer"
        assert current_holder(lock)["job"] == "outer"
    assert current_holder(lock) is None


def test_two_threads_never_share_the_slot(tmp_path):
    # the nested-slot shortcut must not let a second thread of the same process in
    lock = tmp_path / "gpu.lock"
    inside = 0
    most = 0
    count_lock = threading.Lock()

    def job(n):
        nonlocal inside, most
        with gpu_slot(f"thread-{n}", lock_path=lock):
            with count_lock:
                inside += 1
                most = max(most, inside)
            time.sleep(0.2)
            with count_lock:
                inside -= 1

    threads = [threading.Thread(target=job, args=(n,)) for n in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert most == 1


def test_forked_child_does_not_inherit_the_slot(tmp_path):
    # a child forked while the parent holds the slot must wait for it like any other process
    lock = tmp_path / "gpu.lock"
    with gpu_slot("parent", lock_path=lock):
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                with gpu_slot("child", timeout_s=0.3, lock_path=lock):
                    pass
            except GpuSlotTimeout:
                code = 0
            finally:
                os._exit(code)
        _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0


@pytest.mark.gpu
def test_gpu_marked_tests_hold_the_slot(request):
    assert current_holder()["job"] == f"pytest:{request.node.name}"
