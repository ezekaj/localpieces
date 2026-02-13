"""Clipboard monitor - async polling with source app tracking."""
from __future__ import annotations
import asyncio
import hashlib
import logging
import subprocess
from typing import Callable, Awaitable
import pyperclip
from localpieces.config import CLIPBOARD_POLL_INTERVAL, MIN_CLIP_LENGTH

logger = logging.getLogger(__name__)


class ClipboardMonitor:
    """Monitors clipboard for new content."""

    def __init__(self, on_new_clip: Callable[[str, str], Awaitable[None]] | None = None):
        self._running = False
        self._last_hash = ""
        self._on_new_clip = on_new_clip
        self._task: asyncio.Task | None = None

    @property
    def running(self) -> bool:
        return self._running

    def start(self):
        """Start monitoring clipboard. Must be called from async context."""
        if self._running:
            return
        self._running = True
        try:
            loop = asyncio.get_running_loop()
            self._task = loop.create_task(self._poll_loop())
            logger.info("Clipboard monitor started")
        except RuntimeError:
            logger.error("Cannot start clipboard monitor: no running event loop")
            self._running = False

    def stop(self):
        """Stop monitoring clipboard."""
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = None
        logger.info("Clipboard monitor stopped")

    async def _poll_loop(self):
        # Initialize with current clipboard to avoid capturing stale content
        try:
            current = pyperclip.paste()
            if current:
                self._last_hash = hashlib.md5(current.encode()).hexdigest()
        except Exception:
            pass

        while self._running:
            try:
                await asyncio.sleep(CLIPBOARD_POLL_INTERVAL)
                try:
                    content = pyperclip.paste()
                except Exception:
                    continue

                if not content or len(content.strip()) < MIN_CLIP_LENGTH:
                    continue

                content_hash = hashlib.md5(content.encode()).hexdigest()
                if content_hash == self._last_hash:
                    continue

                self._last_hash = content_hash
                source_app = self._get_source_app()

                if self._on_new_clip:
                    try:
                        await self._on_new_clip(content, source_app)
                    except Exception as e:
                        logger.error(f"Clip handler error: {e}")

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Clipboard poll error: {e}")

    def _get_source_app(self) -> str:
        """Get the frontmost application name (macOS)."""
        try:
            result = subprocess.run(
                ["osascript", "-e",
                 'tell application "System Events" to get name of first application process whose frontmost is true'],
                capture_output=True, text=True, timeout=2,
            )
            return result.stdout.strip()
        except Exception:
            return ""
