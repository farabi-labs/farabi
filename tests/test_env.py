import sys

import pytest
import torch


def test_python_version():
    assert sys.version_info[:2] == (3, 12)


@pytest.mark.gpu
def test_cuda_matmul_runs_on_the_5070():
    assert torch.cuda.is_available()
    assert "5070" in torch.cuda.get_device_name(0)
    x = torch.randn(1024, 1024, device="cuda")
    assert torch.isfinite((x @ x).sum()).item()
