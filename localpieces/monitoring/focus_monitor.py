"""Focus monitor - active window tracking with time tracking and app durations."""
from __future__ import annotations
import asyncio
import logging
import subprocess
from collections import defaultdict
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class FocusMonitor:
    """Tracks the active/focused application with duration tracking."""

    def __init__(self):
        self._running = False
        self._task = None
        self.current_app = ""
        self.current_window = ""
        self.focus_history: list[dict] = []
        self._max_history = 500
        self._app_durations: dict[str, float] = defaultdict(float)  # app -> total seconds
        self._last_switch_time: float | None = None
        self._session_start: str | None = None

    @property
    def running(self) -> bool:
        return self._running

    def start(self):
        if self._running:
            return
        self._running = True
        self._session_start = datetime.now(timezone.utc).isoformat()
        self._last_switch_time = None
        try:
            loop = asyncio.get_running_loop()
            self._task = loop.create_task(self._poll_loop())
            logger.info("Focus monitor started")
        except RuntimeError:
            logger.error("Cannot start focus monitor: no running event loop")
            self._running = False

    def stop(self):
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = None
        logger.info("Focus monitor stopped")

    async def _poll_loop(self):
        import time as _time
        while self._running:
            try:
                await asyncio.sleep(2.0)
                app, window = self._get_focus()
                now = _time.time()
                if app and app != self.current_app:
                    # Track duration for previous app
                    if self.current_app and self._last_switch_time:
                        duration = now - self._last_switch_time
                        self._app_durations[self.current_app] += duration
                        # Update previous entry with duration
                        if self.focus_history:
                            self.focus_history[-1]["duration_s"] = round(duration, 1)

                    self.current_app = app
                    self.current_window = window
                    self._last_switch_time = now
                    entry = {
                        "app": app,
                        "window": window,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "duration_s": 0,  # filled when next switch happens
                    }
                    self.focus_history.append(entry)
                    if len(self.focus_history) > self._max_history:
                        self.focus_history = self.focus_history[-self._max_history:]
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Focus poll error: {e}")

    def _get_focus(self) -> tuple:
        """Get frontmost app and window title on macOS."""
        try:
            app_result = subprocess.run(
                ["osascript", "-e",
                 'tell application "System Events" to get name of first application process whose frontmost is true'],
                capture_output=True, text=True, timeout=2,
            )
            app = app_result.stdout.strip()
            if not app:
                return "", ""

            # Escape quotes in app name to prevent AppleScript injection
            safe_app = app.replace("\\", "\\\\").replace('"', '\\"')
            win_result = subprocess.run(
                ["osascript", "-e",
                 f'tell application "System Events" to tell process "{safe_app}" to get name of front window'],
                capture_output=True, text=True, timeout=2,
            )
            window = win_result.stdout.strip()
            return app, window
        except Exception:
            return "", ""

    def get_app_durations(self) -> dict:
        """Get total time spent per app (seconds)."""
        return dict(sorted(self._app_durations.items(), key=lambda x: x[1], reverse=True))

    def get_events_in_range(self, start_iso: str | None = None, end_iso: str | None = None) -> list[dict]:
        """Get focus events within a time range."""
        events = self.focus_history
        if start_iso:
            events = [e for e in events if e["timestamp"] >= start_iso]
        if end_iso:
            events = [e for e in events if e["timestamp"] <= end_iso]
        return events

    def get_top_apps(self, limit: int = 10) -> list[dict]:
        """Get top apps by usage time."""
        durations = self.get_app_durations()
        result = []
        for app, secs in list(durations.items())[:limit]:
            result.append({
                "app": app,
                "total_seconds": round(secs, 1),
                "total_minutes": round(secs / 60, 1),
            })
        return result

    def get_status(self) -> dict:
        return {
            "running": self._running,
            "current_app": self.current_app,
            "current_window": self.current_window,
            "history_count": len(self.focus_history),
            "session_start": self._session_start,
            "app_durations": self.get_app_durations(),
            "top_apps": self.get_top_apps(5),
        }
