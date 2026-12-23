"""Pre-flight smoke gate, GraphSpec scratch trainer, and block-local distillation."""

from farabi.train.distill import (
    DistillConfig,
    DistillResult,
    cache_node_activations,
    distill_node_local,
)
from farabi.train.scratch import ScratchConfig, ScratchResult, train_graph_scratch
from farabi.train.smoke import run_preflight_smoke

__all__ = [
    "DistillConfig",
    "DistillResult",
    "ScratchConfig",
    "ScratchResult",
    "cache_node_activations",
    "distill_node_local",
    "run_preflight_smoke",
    "train_graph_scratch",
]
