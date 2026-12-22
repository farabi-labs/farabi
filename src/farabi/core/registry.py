"""Plugin registry mapping (kind, name) pairs to metadata and factories."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from farabi.core.contracts import PluginMeta


class PluginRegistry:
    """Registry of core plugins with static metadata inspection."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], tuple[PluginMeta, Callable[..., Any]]] = {}

    def register(self, meta: PluginMeta, factory: Callable[..., Any]) -> None:
        """Register a plugin factory under ``(meta.kind, meta.name)``."""
        key = (meta.kind, meta.name)
        if key in self._entries:
            raise ValueError(f"Plugin already registered for ({meta.kind!r}, {meta.name!r})")
        self._entries[key] = (meta, factory)

    def get(self, kind: str, name: str) -> tuple[PluginMeta, Callable[..., Any]]:
        """Look up ``(meta, factory)`` for ``(kind, name)``."""
        key = (kind, name)
        if key not in self._entries:
            raise KeyError(f"No plugin registered for ({kind!r}, {name!r})")
        return self._entries[key]

    def describe(self, kind: str | None = None) -> list[dict[str, Any]]:
        """Return JSON-safe metadata dictionaries for registered plugins."""
        items = sorted(self._entries.items(), key=lambda pair: pair[0])
        if kind is not None:
            items = [item for item in items if item[0][0] == kind]
        return [meta.to_dict() for _, (meta, _) in items]


REGISTRY = PluginRegistry()
