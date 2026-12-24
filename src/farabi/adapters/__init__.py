"""Donor model transplant adapters and HF-free safetensors package loader."""

from __future__ import annotations

from farabi.adapters.llama_like import (
    build_llama_like_spec,
    map_llama_like_state_dict,
    transplant_hf_model,
)
from farabi.adapters.export import export_graph_package
from farabi.adapters.package import load_graph_package
from farabi.adapters.parity import (
    DEFAULT_PARITY_THRESHOLDS,
    ParityReport,
    verify_logit_parity,
)

__all__ = [
    "DEFAULT_PARITY_THRESHOLDS",
    "ParityReport",
    "build_llama_like_spec",
    "export_graph_package",
    "load_graph_package",
    "map_llama_like_state_dict",
    "transplant_hf_model",
    "verify_logit_parity",
]
