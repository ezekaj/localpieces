"""Screen monitor - captures screenshots, diff detection, and Qwen VL analysis."""
from __future__ import annotations
import base64
import json
import logging
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

LMSTUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL = "qwen/qwen3-vl-30b"

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class ScreenMonitor:
    """Captures screenshots with diff detection and Qwen 3 VL analysis."""

    def __init__(self, interval: float = 10.0):
        self.interval = interval  # seconds between captures
        self._running = False
        self._thread: threading.Thread | None = None
        self._last_analysis: dict = {}
        self._history: list[dict] = []
        self._max_history = 50
        self._on_analysis = None  # callback(analysis_dict)
        self._last_screenshot: bytes | None = None
        self._diff_threshold = 0.02  # MSE threshold to consider "changed"
        self._diff_only = False  # only analyze if screen changed

    def capture_screenshot(self) -> bytes | None:
        """Capture the current screen as PNG bytes."""
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                tmp_path = f.name
            subprocess.run(
                ["screencapture", "-x", "-t", "png", tmp_path],
                check=True, capture_output=True, timeout=5,
            )
            data = Path(tmp_path).read_bytes()
            Path(tmp_path).unlink(missing_ok=True)
            return data
        except Exception as e:
            logger.error(f"Screenshot failed: {e}")
            return None

    def analyze_screenshot(self, image_bytes: bytes, prompt: str = "") -> dict:
        """Send screenshot to Qwen 3 VL and get analysis."""
        if not prompt:
            prompt = (
                "Describe what you see on this screen. "
                "Focus on: which apps are open, what the user is working on, "
                "any code visible, any errors or important information. "
                "Be concise (3-5 sentences)."
            )

        img_b64 = base64.b64encode(image_bytes).decode()

        payload = json.dumps({
            "model": MODEL,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}
                ]}
            ],
            "max_tokens": 500,
        }).encode()

        try:
            req = urllib.request.Request(
                LMSTUDIO_URL,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())

            choice = data["choices"][0]
            text = choice["message"]["content"]
            usage = data.get("usage", {})

            result = {
                "description": text,
                "model": MODEL,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "tokens": usage.get("completion_tokens", 0),
                "image_size_kb": len(image_bytes) // 1024,
            }
            self._last_analysis = result
            return result
        except Exception as e:
            logger.error(f"Vision analysis failed: {e}")
            return {"description": f"Error: {e}", "model": MODEL, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}

    def compute_diff(self, img1_bytes: bytes, img2_bytes: bytes) -> dict:
        """Compare two screenshots and return diff metrics + changed regions."""
        if not CV2_AVAILABLE:
            return {"changed": True, "mse": -1, "ssim": -1, "regions": []}
        try:
            arr1 = np.frombuffer(img1_bytes, dtype=np.uint8)
            arr2 = np.frombuffer(img2_bytes, dtype=np.uint8)
            im1 = cv2.imdecode(arr1, cv2.IMREAD_GRAYSCALE)
            im2 = cv2.imdecode(arr2, cv2.IMREAD_GRAYSCALE)
            if im1 is None or im2 is None:
                return {"changed": True, "mse": -1, "ssim": -1, "regions": []}

            # Resize to same size
            h = min(im1.shape[0], im2.shape[0])
            w = min(im1.shape[1], im2.shape[1])
            im1 = cv2.resize(im1, (w, h))
            im2 = cv2.resize(im2, (w, h))

            # MSE
            diff = im1.astype(float) - im2.astype(float)
            mse = float(np.mean(diff ** 2))

            # SSIM (simplified)
            mu1, mu2 = im1.mean(), im2.mean()
            s1, s2 = im1.std(), im2.std()
            cov = np.mean((im1 - mu1) * (im2 - mu2))
            c1, c2 = 6.5025, 58.5225
            ssim = float(((2 * mu1 * mu2 + c1) * (2 * cov + c2)) /
                         ((mu1**2 + mu2**2 + c1) * (s1**2 + s2**2 + c2)))

            changed = mse > (self._diff_threshold * 255 * 255)

            # Find changed regions via absolute diff + contours
            regions = []
            if changed:
                abs_diff = cv2.absdiff(im1, im2)
                _, thresh = cv2.threshold(abs_diff, 30, 255, cv2.THRESH_BINARY)
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
                dilated = cv2.dilate(thresh, kernel, iterations=2)
                contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in contours:
                    x, y, cw, ch = cv2.boundingRect(c)
                    if cw * ch > 500:  # filter tiny regions
                        regions.append({"x": int(x), "y": int(y), "width": int(cw), "height": int(ch)})

            return {"changed": changed, "mse": round(mse, 2), "ssim": round(ssim, 4),
                    "regions": regions, "region_count": len(regions)}
        except Exception as e:
            logger.error(f"Diff computation failed: {e}")
            return {"changed": True, "mse": -1, "ssim": -1, "regions": []}

    def capture_and_analyze(self, prompt: str = "") -> dict:
        """Capture screenshot and analyze in one call."""
        image = self.capture_screenshot()
        if not image:
            return {"description": "Screenshot capture failed", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}

        # Check diff if we have a previous screenshot
        diff_info = None
        if self._last_screenshot and self._diff_only:
            diff_info = self.compute_diff(self._last_screenshot, image)
            if not diff_info["changed"]:
                self._last_screenshot = image
                return {"description": "No significant change detected", "skipped": True,
                        "diff": diff_info, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}

        self._last_screenshot = image
        result = self.analyze_screenshot(image, prompt)
        if diff_info:
            result["diff"] = diff_info
        return result

    def capture_diff_only(self) -> dict:
        """Capture and return only the diff info (no VL analysis)."""
        image = self.capture_screenshot()
        if not image:
            return {"error": "Capture failed"}
        if not self._last_screenshot:
            self._last_screenshot = image
            return {"first_capture": True, "message": "Baseline captured"}
        diff = self.compute_diff(self._last_screenshot, image)
        self._last_screenshot = image
        return diff

    def start(self, interval: float = None, on_analysis=None, diff_only: bool = False):
        """Start live screen monitoring."""
        if self._running:
            return
        if interval:
            self.interval = interval
        if on_analysis:
            self._on_analysis = on_analysis
        self._diff_only = diff_only
        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        logger.info(f"Screen monitor started (every {self.interval}s)")

    def stop(self):
        """Stop live screen monitoring."""
        self._running = False
        logger.info("Screen monitor stopped")

    def _monitor_loop(self):
        while self._running:
            try:
                result = self.capture_and_analyze()
                if result and "Error" not in result.get("description", ""):
                    self._history.append(result)
                    if len(self._history) > self._max_history:
                        self._history = self._history[-self._max_history:]
                    if self._on_analysis:
                        try:
                            self._on_analysis(result)
                        except Exception:
                            pass
                    logger.debug(f"Screen analysis: {result['description'][:80]}...")
            except Exception as e:
                logger.error(f"Monitor loop error: {e}")
            time.sleep(self.interval)

    @property
    def running(self) -> bool:
        return self._running

    @property
    def last_analysis(self) -> dict:
        return self._last_analysis

    @property
    def history(self) -> list[dict]:
        return list(self._history)

    def get_status(self) -> dict:
        return {
            "running": self._running,
            "interval": self.interval,
            "history_count": len(self._history),
            "last_analysis": self._last_analysis,
        }
