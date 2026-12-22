"""Pure stdlib + PyTorch modular core contracts, state, registry, and events."""

from farabi.core.contracts import (
    ChannelMixer,
    DepthSchedule,
    Encoder,
    ExecContext,
    MemoryModule,
    PlacementSpec,
    PluginMeta,
    PrecisionSpec,
    Readout,
    SequenceMixer,
    StateScaling,
)
from farabi.core.events import EVENT_SCHEMA_VERSION, EventEmitter
from farabi.core.registry import REGISTRY, PluginRegistry
from farabi.core.state import CoreState

__all__ = [
    "ChannelMixer",
    "CoreState",
    "DepthSchedule",
    "EVENT_SCHEMA_VERSION",
    "Encoder",
    "EventEmitter",
    "ExecContext",
    "MemoryModule",
    "PlacementSpec",
    "PluginMeta",
    "PluginRegistry",
    "PrecisionSpec",
    "REGISTRY",
    "Readout",
    "SequenceMixer",
    "StateScaling",
]
