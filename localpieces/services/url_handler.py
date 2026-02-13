"""URL scheme handler for pieces:// deep linking."""
from __future__ import annotations
import logging
import urllib.parse

logger = logging.getLogger(__name__)

SCHEME = "pieces"


class URLHandler:
    """Handle pieces:// URLs for deep linking into LocalPieces."""

    def __init__(self, base_url: str = "http://127.0.0.1:10000"):
        self.base_url = base_url
        self._routes = {
            "asset": self._handle_asset,
            "search": self._handle_search,
            "add": self._handle_add,
            "clipboard": self._handle_clipboard,
            "chat": self._handle_chat,
            "screen": self._handle_screen,
        }

    def parse_url(self, url: str) -> dict:
        """Parse a pieces:// URL into action and parameters.

        Examples:
            pieces://asset/abc123
            pieces://search?q=hello+world
            pieces://add?content=code&language=python
            pieces://clipboard/toggle?enabled=true
        """
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != SCHEME:
            return {"error": f"Unknown scheme: {parsed.scheme}"}

        action = parsed.netloc or parsed.path.strip("/").split("/")[0]
        path_parts = [p for p in parsed.path.strip("/").split("/") if p]
        params = dict(urllib.parse.parse_qs(parsed.query, keep_blank_values=True))
        # Flatten single-value params
        params = {k: v[0] if len(v) == 1 else v for k, v in params.items()}

        return {
            "action": action,
            "path": path_parts,
            "params": params,
            "raw": url,
        }

    def handle(self, url: str) -> dict:
        """Handle a pieces:// URL and return the redirect/action info."""
        parsed = self.parse_url(url)
        if "error" in parsed:
            return parsed

        action = parsed["action"]
        handler = self._routes.get(action)
        if not handler:
            return {"error": f"Unknown action: {action}", "available": list(self._routes.keys())}

        return handler(parsed)

    def build_url(self, action: str, path: list[str] | None = None,
                  params: dict | None = None) -> str:
        """Build a pieces:// URL."""
        url = f"{SCHEME}://{action}"
        if path:
            url += "/" + "/".join(path)
        if params:
            url += "?" + urllib.parse.urlencode(params)
        return url

    def _handle_asset(self, parsed: dict) -> dict:
        asset_id = parsed["path"][0] if parsed["path"] else parsed["params"].get("id")
        if not asset_id:
            return {"redirect": f"{self.base_url}/ui#browse", "panel": "browse"}
        return {"redirect": f"{self.base_url}/assets/{asset_id}", "panel": "browse", "asset_id": asset_id}

    def _handle_search(self, parsed: dict) -> dict:
        query = parsed["params"].get("q", "")
        return {"redirect": f"{self.base_url}/ui#search", "panel": "search", "query": query}

    def _handle_add(self, parsed: dict) -> dict:
        return {"redirect": f"{self.base_url}/ui#add", "panel": "add", "params": parsed["params"]}

    def _handle_clipboard(self, parsed: dict) -> dict:
        action = parsed["path"][0] if parsed["path"] else "status"
        return {"redirect": f"{self.base_url}/ui#clipboard", "panel": "clipboard", "action": action}

    def _handle_chat(self, parsed: dict) -> dict:
        message = parsed["params"].get("message", "")
        return {"redirect": f"{self.base_url}/ui#chat", "panel": "chat", "message": message}

    def _handle_screen(self, parsed: dict) -> dict:
        action = parsed["path"][0] if parsed["path"] else "status"
        return {"redirect": f"{self.base_url}/ui#screen", "panel": "screen", "action": action}

    def get_status(self) -> dict:
        return {
            "scheme": SCHEME,
            "base_url": self.base_url,
            "available_actions": list(self._routes.keys()),
        }
