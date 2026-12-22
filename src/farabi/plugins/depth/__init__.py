"""Depth schedule plugins."""

from farabi.plugins.depth.adaptive_halt import AdaptiveHaltSchedule
from farabi.plugins.depth.damped_loop import DampedLoopSchedule
from farabi.plugins.depth.sequential import SequentialSchedule

__all__ = ["AdaptiveHaltSchedule", "DampedLoopSchedule", "SequentialSchedule"]
