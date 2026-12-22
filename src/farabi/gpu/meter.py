"""Peak VRAM and throughput measurement."""

import os
import subprocess

import torch


def _selected_gpu_uuid() -> str | None:
    """UUID of the active CUDA device, honoring CUDA_VISIBLE_DEVICES when set."""
    if torch.cuda.is_initialized():
        try:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            raw_uuid = getattr(props, "uuid", None)
            if raw_uuid is not None:
                text = str(raw_uuid).strip()
                return text if text.startswith("GPU-") else f"GPU-{text}"
        except RuntimeError:
            pass
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        first = visible.split(",", 1)[0].strip()
        if first.startswith("GPU-"):
            return first
        selector = first
    else:
        selector = "0"
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--id={selector}", "--query-gpu=uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError, RuntimeError):
        return None
    if proc.returncode != 0:
        return None
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return lines[0] if lines else None


def sample_process_overhead_mib(reserved_mib: float = 0.0) -> tuple[float, str]:
    """Current process non-allocator GPU memory in MiB, plus its source tag.

    Subtracts ``reserved_mib`` (PyTorch's allocator cache) so re-entering ``VramMeter``
    never double-counts PyTorch tensors. Returns ``(0.0, "unavailable")`` when per-process
    telemetry is absent (e.g., WSL2 virtualization or no NVIDIA driver) rather than
    misreporting total memory used by unrelated processes on GPU 0.
    """
    gpu_uuid = _selected_gpu_uuid()
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return 0.0, "unavailable"
    if proc.returncode != 0:
        return 0.0, "unavailable"
    pid = str(os.getpid())
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        row_uuid, row_pid, used_raw = parts[0], parts[1], parts[2]
        if row_pid != pid:
            continue
        if gpu_uuid is not None and row_uuid != gpu_uuid:
            continue
        try:
            used_mib = float(used_raw)
        except ValueError:
            return 0.0, "unavailable"
        return max(0.0, used_mib - reserved_mib), "nvidia-smi-process"
    return 0.0, "unavailable"


def measure_idle_context_mib() -> float:
    """Current process non-allocator GPU memory in MiB, or 0.0 when unavailable."""
    reserved = torch.cuda.memory_reserved() / 2**20 if torch.cuda.is_initialized() else 0.0
    mib, _ = sample_process_overhead_mib(reserved_mib=reserved)
    return mib


class VramMeter:
    """Peak CUDA memory PyTorch held inside the block, in MiB, as .peak_mib after exit.

    This is the reserved peak (tensors plus the allocator's cache), because that is what the
    process really takes from the card and what a VRAM budget has to be checked against.
    .allocated_mib is the tensors alone. Neither includes the CUDA context itself, a fixed
    few hundred MiB per process that nvidia-smi shows and PyTorch cannot see.

    .idle_context_mib samples this process's non-allocator GPU memory via nvidia-smi
    (subtracting PyTorch reserved memory to avoid double counting, and returning 0.0 with
    .idle_context_source="unavailable" when per-process telemetry is absent). When CUDA
    was not initialized on entry, overhead is sampled on exit so startup context memory is
    captured when available.

    Does not create a CUDA context: if CUDA is not initialised on entry the peak
    counter is already fresh, and if nothing in the block used CUDA, peak_mib is 0.0.
    """

    def __init__(self) -> None:
        self.peak_mib: float = 0.0
        self.allocated_mib: float = 0.0
        self.idle_context_mib: float = 0.0
        self.idle_context_source: str = "unavailable"
        self._cuda_was_initialized: bool = False

    @property
    def total_estimated_mib(self) -> float:
        return self.peak_mib + self.idle_context_mib

    def __enter__(self) -> "VramMeter":
        self._cuda_was_initialized = torch.cuda.is_initialized()
        if self._cuda_was_initialized:
            torch.cuda.empty_cache()  # drop cache left by earlier work, so the peak is this block's
            torch.cuda.reset_peak_memory_stats()
            reserved = torch.cuda.memory_reserved() / 2**20
            self.idle_context_mib, self.idle_context_source = sample_process_overhead_mib(
                reserved_mib=reserved
            )
        else:
            self.idle_context_mib = 0.0
            self.idle_context_source = "pending"
        return self

    def __exit__(self, *exc) -> None:
        if torch.cuda.is_initialized():
            self.peak_mib = torch.cuda.max_memory_reserved() / 2**20
            self.allocated_mib = torch.cuda.max_memory_allocated() / 2**20
            if not self._cuda_was_initialized:
                reserved = torch.cuda.memory_reserved() / 2**20
                self.idle_context_mib, self.idle_context_source = sample_process_overhead_mib(
                    reserved_mib=reserved
                )
        elif not self._cuda_was_initialized:
            self.idle_context_source = "unavailable"


def tokens_per_second(n_tokens: int, seconds: float) -> float:
    return n_tokens / seconds if seconds > 0 else 0.0
