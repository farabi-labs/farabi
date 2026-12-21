"""Pre-flight smoke gate and GraphSpec scratch trainer."""

from farabi.train.scratch import ScratchConfig, ScratchResult, train_graph_scratch
from farabi.train.smoke import run_preflight_smoke

__all__ = [
    "ScratchConfig",
    "ScratchResult",
    "run_preflight_smoke",
    "train_graph_scratch",
]
