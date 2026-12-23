"""Plugin registry mapping (kind, name) pairs to metadata, factories, and estimators."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import Any

from farabi.core.contracts import PluginMeta


@dataclass(frozen=True)
class NodeMemoryHint:
    """Plugin-owned memory estimate hint for graph validation before allocation."""

    param_count: float
    state_bytes_per_token: float = 0.0
    fixed_state_bytes: float = 0.0

    def __post_init__(self) -> None:
        for field_name in ("param_count", "state_bytes_per_token", "fixed_state_bytes"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"NodeMemoryHint.{field_name} must be a finite non-negative number, got {value!r}"
                )
            try:
                is_finite = math.isfinite(value)
            except OverflowError:
                is_finite = False
            if not is_finite or value < 0:
                raise ValueError(
                    f"NodeMemoryHint.{field_name} must be a finite non-negative number, got {value!r}"
                )


NodeMemoryEstimator = Callable[[Mapping[str, Any], str], NodeMemoryHint]


class PluginRegistry:
    """Registry of core plugins with static metadata inspection."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], tuple[PluginMeta, Callable[..., Any]]] = {}
        self._estimators: dict[tuple[str, str], NodeMemoryEstimator] = {}

    def register(
        self,
        meta: PluginMeta,
        factory: Callable[..., Any],
        *,
        estimator: NodeMemoryEstimator | None = None,
    ) -> None:
        """Register a plugin factory (and optional memory estimator) under ``(meta.kind, meta.name)``."""
        key = (meta.kind, meta.name)
        if key in self._entries:
            raise ValueError(f"Plugin already registered for ({meta.kind!r}, {meta.name!r})")
        self._entries[key] = (meta, factory)
        if estimator is not None:
            self._estimators[key] = estimator

    def get(self, kind: str, name: str) -> tuple[PluginMeta, Callable[..., Any]]:
        """Look up ``(meta, factory)`` for ``(kind, name)``."""
        key = (kind, name)
        if key not in self._entries:
            raise KeyError(f"No plugin registered for ({kind!r}, {name!r})")
        return self._entries[key]

    def get_estimator(self, kind: str, name: str) -> NodeMemoryEstimator | None:
        """Look up the optional memory estimator registered for ``(kind, name)``."""
        return self._estimators.get((kind, name))

    def describe(self, kind: str | None = None) -> list[dict[str, Any]]:
        """Return JSON-safe metadata dictionaries for registered plugins."""
        items = sorted(self._entries.items(), key=lambda pair: pair[0])
        if kind is not None:
            items = [item for item in items if item[0][0] == kind]
        return [meta.to_dict() for _, (meta, _) in items]


REGISTRY = PluginRegistry()
