"""Event system - handler registry with named events, pub/sub, and correlation.

Mirrors runtime_native_events.dylib - event bus with wildcard subscriptions,
metadata extraction, and event correlation for pattern detection.
"""
from __future__ import annotations
import logging
import re
import time
import threading
import fnmatch
from collections import defaultdict
from typing import Callable, Any
from dataclasses import dataclass, field, asdict

logger = logging.getLogger(__name__)


@dataclass
class Event:
    """Represents a system event."""
    name: str
    data: dict
    timestamp: float = field(default_factory=time.time)
    source: str = "system"
    correlation_id: str = ""
    tags: list[str] = field(default_factory=list)


class EventBus:
    """Central event bus with handler registration, wildcard subscriptions, and correlation."""

    SYSTEM_EVENTS = [
        "app_start", "app_stop", "asset_created", "asset_deleted",
        "asset_updated", "clipboard_capture", "search_performed",
        "ocr_completed", "embedding_generated", "error",
        "monitor_start", "monitor_stop", "plugin_loaded",
        "screen_analyzed", "focus_changed", "state_changed",
        "system_started", "system_stopping",
    ]

    def __init__(self):
        self._handlers: dict[str, list[Callable]] = defaultdict(list)
        self._wildcard_handlers: list[tuple[str, Callable]] = []
        self._lock = threading.RLock()
        self._history: list[dict] = []
        self._max_history = 500
        self._correlations: dict[str, list[dict]] = {}
        self._max_correlations = 100
        self._event_counts: dict[str, int] = defaultdict(int)
        self._metadata_extractors: list[Callable] = []

    def on(self, event_name: str, callback: Callable) -> bool:
        """Register a handler for an event. Supports wildcard patterns (*, ?).

        Examples:
            bus.on("asset_*", handler)     # matches asset_created, asset_deleted, etc.
            bus.on("*.error", handler)     # matches ocr.error, embed.error, etc.
            bus.on("system_*", handler)    # matches system_started, system_stopping
        """
        with self._lock:
            if "*" in event_name or "?" in event_name:
                self._wildcard_handlers.append((event_name, callback))
                logger.debug(f"Wildcard handler registered for: {event_name}")
            else:
                self._handlers[event_name].append(callback)
                logger.debug(f"Handler registered for: {event_name}")
            return True

    def off(self, event_name: str, callback: Callable) -> bool:
        """Unregister a handler."""
        with self._lock:
            if "*" in event_name or "?" in event_name:
                self._wildcard_handlers = [
                    (p, cb) for p, cb in self._wildcard_handlers
                    if not (p == event_name and cb == callback)
                ]
                return True
            try:
                self._handlers[event_name].remove(callback)
                return True
            except ValueError:
                return False

    def once(self, event_name: str, callback: Callable) -> bool:
        """Register a one-time handler that auto-unregisters after first call."""
        def wrapper(event_dict):
            callback(event_dict)
            self.off(event_name, wrapper)
        return self.on(event_name, wrapper)

    def add_metadata_extractor(self, extractor: Callable):
        """Add a function that enriches events with metadata.

        The extractor receives (event_name, data) and returns a dict of
        extra metadata to merge into the event data.
        """
        self._metadata_extractors.append(extractor)

    def emit(self, event_name: str, data: dict | None = None,
             source: str = "system", correlation_id: str = "",
             tags: list[str] | None = None) -> int:
        """Emit an event, notifying all handlers. Returns count of notified handlers."""
        event_data = dict(data or {})

        # Run metadata extractors
        for extractor in self._metadata_extractors:
            try:
                extra = extractor(event_name, event_data)
                if extra and isinstance(extra, dict):
                    event_data.update(extra)
            except Exception:
                pass

        event = Event(
            name=event_name, data=event_data, source=source,
            correlation_id=correlation_id, tags=tags or [],
        )
        event_dict = asdict(event)

        # Store in history
        self._history.append(event_dict)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

        # Track counts
        self._event_counts[event_name] += 1

        # Track correlation
        if correlation_id:
            if correlation_id not in self._correlations:
                self._correlations[correlation_id] = []
            self._correlations[correlation_id].append(event_dict)
            # Limit correlation groups
            if len(self._correlations) > self._max_correlations:
                oldest = next(iter(self._correlations))
                del self._correlations[oldest]

        # Collect matching handlers
        with self._lock:
            handlers = list(self._handlers.get(event_name, []))
            # Check wildcard patterns
            for pattern, cb in self._wildcard_handlers:
                if fnmatch.fnmatch(event_name, pattern):
                    handlers.append(cb)

        notified = 0
        for handler in handlers:
            try:
                handler(event_dict)
                notified += 1
            except Exception as e:
                logger.error(f"Event handler error for {event_name}: {e}")
        return notified

    def get_history(self, event_name: str | None = None, limit: int = 50,
                    source: str | None = None, since: float | None = None) -> list[dict]:
        """Get event history with optional filters."""
        filtered = self._history
        if event_name:
            if "*" in event_name or "?" in event_name:
                filtered = [e for e in filtered if fnmatch.fnmatch(e["name"], event_name)]
            else:
                filtered = [e for e in filtered if e["name"] == event_name]
        if source:
            filtered = [e for e in filtered if e.get("source") == source]
        if since:
            filtered = [e for e in filtered if e.get("timestamp", 0) >= since]
        return filtered[-limit:]

    def get_correlated(self, correlation_id: str) -> list[dict]:
        """Get all events with the same correlation ID."""
        return self._correlations.get(correlation_id, [])

    def get_event_counts(self) -> dict[str, int]:
        """Get counts of all event types."""
        return dict(self._event_counts)

    def get_event_rate(self, window_seconds: float = 60.0) -> dict[str, float]:
        """Get events per second in the given time window."""
        cutoff = time.time() - window_seconds
        recent = [e for e in self._history if e.get("timestamp", 0) >= cutoff]
        counts: dict[str, int] = defaultdict(int)
        for e in recent:
            counts[e["name"]] += 1
        return {k: round(v / window_seconds, 2) for k, v in counts.items()}

    def list_handlers(self) -> dict[str, int]:
        """List registered event names and handler counts."""
        with self._lock:
            result = {k: len(v) for k, v in self._handlers.items() if v}
            for pattern, _ in self._wildcard_handlers:
                result[f"[wildcard] {pattern}"] = result.get(f"[wildcard] {pattern}", 0) + 1
            return result

    def clear_history(self):
        """Clear event history."""
        self._history.clear()
        self._correlations.clear()
        self._event_counts.clear()


class AppState:
    """Observable application state with change listeners."""

    def __init__(self, event_bus: EventBus):
        self._state: dict[str, Any] = {}
        self._event_bus = event_bus

    def get(self, key: str, default: Any = None) -> Any:
        return self._state.get(key, default)

    def set(self, key: str, value: Any):
        old = self._state.get(key)
        self._state[key] = value
        if old != value:
            self._event_bus.emit("state_changed", {
                "key": key, "old_value": str(old), "new_value": str(value)
            })

    def update(self, updates: dict):
        for k, v in updates.items():
            self.set(k, v)

    def all(self) -> dict:
        return dict(self._state)
