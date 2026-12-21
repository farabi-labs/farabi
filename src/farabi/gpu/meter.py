"""Peak VRAM and throughput measurement."""

import subprocess

import torch


def measure_idle_context_mib() -> float:
    """Current GPU memory used in MiB from nvidia-smi, or 0.0 when unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return 0.0
    if proc.returncode != 0:
        return 0.0
    lines = proc.stdout.strip().splitlines()
    if not lines:
        return 0.0
    try:
        return float(lines[0].strip())
    except ValueError:
        return 0.0


class VramMeter:
    """Peak CUDA memory PyTorch held inside the block, in MiB, as .peak_mib after exit.

    This is the reserved peak (tensors plus the allocator's cache), because that is what the
    process really takes from the card and what a VRAM budget has to be checked against.
    .allocated_mib is the tensors alone. Neither includes the CUDA context itself, a fixed
    few hundred MiB per process that nvidia-smi shows and PyTorch cannot see.

    .idle_context_mib samples nvidia-smi on entry (0.0 without CUDA/nvidia-smi), and
    .total_estimated_mib reports peak_mib + idle_context_mib.

    Does not create a CUDA context: if CUDA is not initialised on entry the peak
    counter is already fresh, and if nothing in the block used CUDA, peak_mib is 0.0.
    """

    def __init__(self) -> None:
        self.peak_mib: float = 0.0
        self.allocated_mib: float = 0.0
        self.idle_context_mib: float = 0.0

    @property
    def total_estimated_mib(self) -> float:
        return self.peak_mib + self.idle_context_mib

    def __enter__(self) -> "VramMeter":
        self.idle_context_mib = measure_idle_context_mib()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()  # drop cache left by earlier work, so the peak is this block's
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, *exc) -> None:
        if torch.cuda.is_initialized():
            self.peak_mib = torch.cuda.max_memory_reserved() / 2**20
            self.allocated_mib = torch.cuda.max_memory_allocated() / 2**20


def tokens_per_second(n_tokens: int, seconds: float) -> float:
    return n_tokens / seconds if seconds > 0 else 0.0
