"""Plugin system - register and manage extensions."""
from __future__ import annotations
import logging
from typing import Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PluginInfo:
    name: str
    version: str
    description: str
    enabled: bool = True


class PluginManager:
    """Manages registered plugins."""

    def __init__(self):
        self._plugins: dict[str, PluginInfo] = {}
        self._instances: dict[str, Any] = {}

    def register(self, name: str, version: str = "1.0", description: str = "",
                 instance: Any = None) -> bool:
        """Register a plugin."""
        self._plugins[name] = PluginInfo(
            name=name, version=version, description=description
        )
        if instance:
            self._instances[name] = instance
        logger.info(f"Plugin registered: {name} v{version}")
        return True

    def unregister(self, name: str) -> bool:
        """Unregister a plugin."""
        if name in self._plugins:
            del self._plugins[name]
            self._instances.pop(name, None)
            return True
        return False

    def get(self, name: str) -> Any | None:
        """Get a plugin instance."""
        return self._instances.get(name)

    def list_plugins(self) -> list[dict]:
        """List all registered plugins."""
        return [
            {"name": p.name, "version": p.version, "description": p.description, "enabled": p.enabled}
            for p in self._plugins.values()
        ]

    def enable(self, name: str) -> bool:
        if name in self._plugins:
            self._plugins[name].enabled = True
            return True
        return False

    def disable(self, name: str) -> bool:
        if name in self._plugins:
            self._plugins[name].enabled = False
            return True
        return False

    @property
    def count(self) -> int:
        return len(self._plugins)
