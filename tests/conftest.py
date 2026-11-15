import pytest

from farabi.gpu.queue import gpu_slot


@pytest.fixture(autouse=True)
def _gpu_slot_for_gpu_tests(request):
    """GPU tests from parallel agents queue on the one GPU slot instead of colliding."""
    if request.node.get_closest_marker("gpu") is None:
        yield
        return
    with gpu_slot(f"pytest:{request.node.name}"):
        yield
