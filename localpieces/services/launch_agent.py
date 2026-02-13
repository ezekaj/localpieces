"""macOS LaunchAgent for auto-start at login."""
from __future__ import annotations
import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

PLIST_NAME = "com.localpieces.server"
PLIST_DIR = Path.home() / "Library" / "LaunchAgents"


class LaunchAgentService:
    """Manage macOS LaunchAgent for LocalPieces auto-start."""

    def __init__(self, port: int = 10000):
        self.port = port
        self.plist_path = PLIST_DIR / f"{PLIST_NAME}.plist"
        self._python = sys.executable
        self._run_script = str(Path(__file__).resolve().parent.parent.parent / "run.py")

    def _plist_content(self) -> str:
        log_dir = Path.home() / "Library" / "Logs" / "LocalPieces"
        log_dir.mkdir(parents=True, exist_ok=True)
        return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{PLIST_NAME}</string>
    <key>ProgramArguments</key>
    <array>
        <string>{self._python}</string>
        <string>{self._run_script}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>StandardOutPath</key>
    <string>{log_dir}/stdout.log</string>
    <key>StandardErrorPath</key>
    <string>{log_dir}/stderr.log</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin</string>
    </dict>
    <key>ThrottleInterval</key>
    <integer>10</integer>
</dict>
</plist>"""

    def install(self) -> dict:
        """Install the LaunchAgent plist."""
        try:
            PLIST_DIR.mkdir(parents=True, exist_ok=True)
            self.plist_path.write_text(self._plist_content())
            logger.info(f"LaunchAgent installed at {self.plist_path}")
            return {"installed": True, "path": str(self.plist_path)}
        except Exception as e:
            logger.error(f"Failed to install LaunchAgent: {e}")
            return {"installed": False, "error": str(e)}

    def uninstall(self) -> dict:
        """Remove the LaunchAgent plist."""
        try:
            self.unload()
            if self.plist_path.exists():
                self.plist_path.unlink()
            logger.info("LaunchAgent uninstalled")
            return {"uninstalled": True}
        except Exception as e:
            return {"uninstalled": False, "error": str(e)}

    def load(self) -> dict:
        """Load (enable) the LaunchAgent."""
        try:
            result = subprocess.run(
                ["launchctl", "load", str(self.plist_path)],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0:
                return {"loaded": True}
            return {"loaded": False, "error": result.stderr.strip()}
        except Exception as e:
            return {"loaded": False, "error": str(e)}

    def unload(self) -> dict:
        """Unload (disable) the LaunchAgent."""
        try:
            result = subprocess.run(
                ["launchctl", "unload", str(self.plist_path)],
                capture_output=True, text=True, timeout=10,
            )
            return {"unloaded": True}
        except Exception as e:
            return {"unloaded": False, "error": str(e)}

    def is_installed(self) -> bool:
        return self.plist_path.exists()

    def is_loaded(self) -> bool:
        try:
            result = subprocess.run(
                ["launchctl", "list", PLIST_NAME],
                capture_output=True, text=True, timeout=5,
            )
            return result.returncode == 0
        except Exception:
            return False

    def get_status(self) -> dict:
        return {
            "installed": self.is_installed(),
            "loaded": self.is_loaded(),
            "plist_path": str(self.plist_path),
            "python": self._python,
            "run_script": self._run_script,
        }
