import pytest
import torch

from farabi.gpu.meter import VramMeter, measure_idle_context_mib, tokens_per_second


def test_tokens_per_second():
    assert tokens_per_second(100, 4.0) == 25.0


def test_tokens_per_second_zero_time_is_zero():
    assert tokens_per_second(100, 0.0) == 0.0


def test_vram_meter_exposes_total_estimated_mib():
    with VramMeter() as m:
        pass
    assert m.idle_context_mib >= 0.0
    assert m.total_estimated_mib == m.peak_mib + m.idle_context_mib
    assert isinstance(measure_idle_context_mib(), float)


def test_sample_process_overhead_subtracts_reserved_and_ignores_other_pids(monkeypatch):
    import os
    import subprocess
    from farabi.gpu import meter as meter_mod

    monkeypatch.setattr(meter_mod, "_selected_gpu_uuid", lambda: "GPU-AAA")

    def fake_run(cmd, **kwargs):
        pid = os.getpid()
        out = f"GPU-AAA, 999999, 4000\nGPU-BBB, {pid}, 2000\nGPU-AAA, {pid}, 800\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(meter_mod.subprocess, "run", fake_run)
    mib, source = meter_mod.sample_process_overhead_mib(reserved_mib=500.0)
    assert source == "nvidia-smi-process"
    assert mib == 300.0

    # When compute-apps is empty (e.g., WSL2), return 0.0 / unavailable instead of other processes.
    monkeypatch.setattr(
        meter_mod.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
    )
    mib_empty, source_empty = meter_mod.sample_process_overhead_mib(reserved_mib=100.0)
    assert (mib_empty, source_empty) == (0.0, "unavailable")


def test_selected_gpu_uuid_respects_cuda_visible_devices(monkeypatch):
    import subprocess
    from farabi.gpu import meter as meter_mod

    monkeypatch.setattr(meter_mod.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-CUSTOM-123,GPU-OTHER")
    assert meter_mod._selected_gpu_uuid() == "GPU-CUSTOM-123"

    seen_cmds = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="GPU-PHYS-1\n", stderr="")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(meter_mod.subprocess, "run", fake_run)
    assert meter_mod._selected_gpu_uuid() == "GPU-PHYS-1"
    assert "--id=1" in seen_cmds[-1]


@pytest.mark.gpu
def test_vram_meter_measures_peak_of_an_allocation():
    with VramMeter() as m:
        x = torch.empty(64 * 2**20, dtype=torch.uint8, device="cuda")  # 64 MiB
        del x
    assert 64 <= m.allocated_mib <= m.peak_mib < 1024
