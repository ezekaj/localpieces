"""Resource monitor - CPU/memory/FD limits via psutil."""
from __future__ import annotations
import asyncio
import logging
import os
import resource
import psutil
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class ResourceLimits:
    """Manage process resource limits via resource module."""

    @staticmethod
    def get_limits() -> dict:
        """Get current resource limits."""
        limits = {}
        for name in ("RLIMIT_NOFILE", "RLIMIT_AS", "RLIMIT_CPU", "RLIMIT_DATA", "RLIMIT_FSIZE"):
            attr = getattr(resource, name, None)
            if attr is not None:
                soft, hard = resource.getrlimit(attr)
                limits[name] = {"soft": soft, "hard": hard}
        return limits

    @staticmethod
    def set_max_open_files(limit: int) -> dict:
        """Set max open file descriptors."""
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            new_limit = min(limit, hard)
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_limit, hard))
            return {"set": True, "limit": new_limit}
        except Exception as e:
            return {"set": False, "error": str(e)}

    @staticmethod
    def get_open_fds() -> int:
        """Count open file descriptors for current process."""
        pid = os.getpid()
        try:
            return len(psutil.Process(pid).open_files()) + len(psutil.Process(pid).connections())
        except Exception:
            return -1

    @staticmethod
    def get_process_info() -> dict:
        """Get current process resource usage."""
        proc = psutil.Process(os.getpid())
        mem = proc.memory_info()
        return {
            "pid": proc.pid,
            "cpu_percent": proc.cpu_percent(interval=0),
            "memory_rss_mb": round(mem.rss / (1024 * 1024), 1),
            "memory_vms_mb": round(mem.vms / (1024 * 1024), 1),
            "threads": proc.num_threads(),
            "open_files": len(proc.open_files()),
            "connections": len(proc.connections()),
        }


class ResourceMonitor:
    """Monitors system resources with limits management."""

    def __init__(self):
        self._running = False
        self._task = None
        self.snapshots: list[dict] = []
        self._max_snapshots = 60
        self.limits = ResourceLimits()
        self._alerts: list[dict] = []
        self._cpu_threshold = 90.0  # alert if CPU > 90%
        self._memory_threshold = 90.0  # alert if memory > 90%
        # Initialize CPU percent tracking (first call always returns 0)
        psutil.cpu_percent()

    @property
    def running(self) -> bool:
        return self._running

    def start(self):
        if self._running:
            return
        self._running = True
        try:
            loop = asyncio.get_running_loop()
            self._task = loop.create_task(self._poll_loop())
            logger.info("Resource monitor started")
        except RuntimeError:
            logger.error("Cannot start resource monitor: no running event loop")
            self._running = False

    def stop(self):
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = None

    async def _poll_loop(self):
        while self._running:
            try:
                snapshot = self.get_snapshot()
                self.snapshots.append(snapshot)
                if len(self.snapshots) > self._max_snapshots:
                    self.snapshots = self.snapshots[-self._max_snapshots:]

                # Check thresholds
                if snapshot["cpu_percent"] > self._cpu_threshold:
                    self._add_alert("cpu_high", f"CPU at {snapshot['cpu_percent']}%")
                if snapshot["memory_percent"] > self._memory_threshold:
                    self._add_alert("memory_high", f"Memory at {snapshot['memory_percent']}%")

                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Resource poll error: {e}")

    def _add_alert(self, alert_type: str, message: str):
        alert = {
            "type": alert_type,
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._alerts.append(alert)
        if len(self._alerts) > 50:
            self._alerts = self._alerts[-50:]
        logger.warning(f"Resource alert: {message}")

    def get_snapshot(self) -> dict:
        mem = psutil.virtual_memory()
        snapshot = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cpu_percent": psutil.cpu_percent(interval=0),
            "memory_total_gb": round(mem.total / (1024**3), 2),
            "memory_used_gb": round(mem.used / (1024**3), 2),
            "memory_percent": mem.percent,
        }
        try:
            snapshot["disk_usage_percent"] = psutil.disk_usage("/").percent
        except OSError:
            snapshot["disk_usage_percent"] = 0.0
        return snapshot

    def get_status(self) -> dict:
        current = self.get_snapshot()
        return {
            "running": self._running,
            "current": current,
            "snapshot_count": len(self.snapshots),
            "alerts": self._alerts[-10:],
            "process": self.limits.get_process_info(),
            "resource_limits": self.limits.get_limits(),
        }
