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


@pytest.mark.gpu
def test_vram_meter_measures_peak_of_an_allocation():
    with VramMeter() as m:
        x = torch.empty(64 * 2**20, dtype=torch.uint8, device="cuda")  # 64 MiB
        del x
    assert 64 <= m.allocated_mib <= m.peak_mib < 1024
