"""Performance profiling, timing, and batch parallel processing.

Mirrors Pieces OS internal telemetry and parallel execution engine.
"""
from __future__ import annotations
import logging
import time
import threading
import functools
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from typing import Callable, Any

logger = logging.getLogger(__name__)


class Timer:
    """Context manager and decorator for timing code blocks."""

    _timings: dict[str, list[float]] = defaultdict(list)
    _lock = threading.Lock()

    def __init__(self, name: str = "unnamed"):
        self.name = name
        self._start = 0.0
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start
        with self._lock:
            self._timings[self.name].append(self.elapsed)

    @classmethod
    def decorator(cls, name: str | None = None):
        """Use as @Timer.decorator("operation_name")."""
        def wrapper(fn: Callable):
            op_name = name or fn.__qualname__

            @functools.wraps(fn)
            def wrapped(*args, **kwargs):
                with cls(op_name):
                    return fn(*args, **kwargs)
            return wrapped
        return wrapper

    @classmethod
    def get_stats(cls, name: str | None = None) -> dict:
        """Get timing statistics."""
        with cls._lock:
            if name:
                times = cls._timings.get(name, [])
                if not times:
                    return {"name": name, "count": 0}
                return {
                    "name": name,
                    "count": len(times),
                    "total_ms": round(sum(times) * 1000, 2),
                    "avg_ms": round(sum(times) / len(times) * 1000, 2),
                    "min_ms": round(min(times) * 1000, 2),
                    "max_ms": round(max(times) * 1000, 2),
                    "last_ms": round(times[-1] * 1000, 2),
                }
            return {
                k: {
                    "count": len(v),
                    "total_ms": round(sum(v) * 1000, 2),
                    "avg_ms": round(sum(v) / len(v) * 1000, 2),
                    "min_ms": round(min(v) * 1000, 2),
                    "max_ms": round(max(v) * 1000, 2),
                }
                for k, v in cls._timings.items()
            }

    @classmethod
    def reset(cls):
        with cls._lock:
            cls._timings.clear()


class BatchProcessor:
    """Parallel batch processing engine for CPU-bound and I/O-bound tasks."""

    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers

    def map(self, fn: Callable, items: list, **kwargs) -> list:
        """Apply fn to each item in parallel, preserving order."""
        if not items:
            return []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(fn, item, **kwargs): i for i, item in enumerate(items)}
            results = [None] * len(items)
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = {"error": str(e)}
            return results

    def map_with_progress(self, fn: Callable, items: list,
                          on_progress: Callable | None = None, **kwargs) -> list:
        """Apply fn to items with progress callback(completed, total)."""
        if not items:
            return []
        total = len(items)
        completed = 0
        results = [None] * total

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(fn, item, **kwargs): i for i, item in enumerate(items)}
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = {"error": str(e)}
                completed += 1
                if on_progress:
                    on_progress(completed, total)
            return results

    def batch_embed(self, embed_fn: Callable, texts: list[str],
                    batch_size: int = 32) -> list[list[float]]:
        """Batch embedding with chunking for memory efficiency."""
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = embed_fn(batch)
            all_embeddings.extend(embeddings)
        return all_embeddings


class Profiler:
    """Application profiler that tracks operation metrics."""

    def __init__(self):
        self._operations: dict[str, list[dict]] = defaultdict(list)
        self._lock = threading.Lock()
        self._max_per_op = 100

    def record(self, operation: str, duration_ms: float, metadata: dict | None = None):
        """Record a profiling data point."""
        entry = {
            "timestamp": time.time(),
            "duration_ms": round(duration_ms, 2),
            **(metadata or {}),
        }
        with self._lock:
            self._operations[operation].append(entry)
            if len(self._operations[operation]) > self._max_per_op:
                self._operations[operation] = self._operations[operation][-self._max_per_op:]

    def get_report(self) -> dict:
        """Get profiling report for all operations."""
        with self._lock:
            report = {}
            for op, entries in self._operations.items():
                durations = [e["duration_ms"] for e in entries]
                report[op] = {
                    "count": len(entries),
                    "avg_ms": round(sum(durations) / len(durations), 2),
                    "min_ms": round(min(durations), 2),
                    "max_ms": round(max(durations), 2),
                    "total_ms": round(sum(durations), 2),
                    "p95_ms": round(sorted(durations)[int(len(durations) * 0.95)], 2) if len(durations) >= 20 else None,
                    "last_ms": round(durations[-1], 2),
                }
            return report

    def get_operation_history(self, operation: str, limit: int = 50) -> list[dict]:
        """Get recent entries for a specific operation."""
        with self._lock:
            return list(self._operations.get(operation, []))[-limit:]

    def reset(self):
        """Clear all profiling data."""
        with self._lock:
            self._operations.clear()

    def get_status(self) -> dict:
        return {
            "tracked_operations": list(self._operations.keys()),
            "total_entries": sum(len(v) for v in self._operations.values()),
            "timer_stats": Timer.get_stats(),
        }
