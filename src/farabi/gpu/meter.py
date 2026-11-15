"""Peak VRAM and throughput measurement."""

import torch


class VramMeter:
    """Peak CUDA memory allocated inside the block, in MiB, as .peak_mib after exit.

    Does not create a CUDA context: if CUDA is not initialised on entry the peak
    counter is already fresh, and if nothing in the block used CUDA, peak_mib is 0.0.
    """

    def __init__(self) -> None:
        self.peak_mib: float = 0.0

    def __enter__(self) -> "VramMeter":
        if torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, *exc) -> None:
        if torch.cuda.is_initialized():
            self.peak_mib = torch.cuda.max_memory_allocated() / 2**20


def tokens_per_second(n_tokens: int, seconds: float) -> float:
    return n_tokens / seconds if seconds > 0 else 0.0
