"""Hardware profiles, fail-loud precision/placement validation, and memory estimation."""

from farabi.profiles.estimate import BYTES_PER_PARAM, MemoryEstimate, estimate_graph_memory
from farabi.profiles.schema import (
    SUPPORTED_LIVE_MODES,
    HardwareProfile,
    load_profile,
    normalize_placement,
    validate_precision_placement,
)

__all__ = [
    "BYTES_PER_PARAM",
    "HardwareProfile",
    "MemoryEstimate",
    "SUPPORTED_LIVE_MODES",
    "estimate_graph_memory",
    "load_profile",
    "normalize_placement",
    "validate_precision_placement",
]
