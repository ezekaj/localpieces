"""Service discovery - find and register LocalPieces instances on the network."""
from __future__ import annotations
import logging
import socket
import json
import threading
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class ServiceInfo:
    name: str
    address: str
    port: int
    protocol: str = "http"
    version: str = "0.1.0"
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class DiscoveryService:
    """Simple UDP broadcast-based service discovery."""

    BROADCAST_PORT = 19876
    MAGIC = b"LPIECES"

    def __init__(self, service_info: ServiceInfo):
        self.service_info = service_info
        self._known_services: dict[str, ServiceInfo] = {}
        self._running = False
        self._thread: threading.Thread | None = None

    def register_self(self):
        """Broadcast our presence."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            data = self.MAGIC + json.dumps(asdict(self.service_info)).encode()
            sock.sendto(data, ('<broadcast>', self.BROADCAST_PORT))
            sock.close()
            logger.info(f"Broadcast service: {self.service_info.name}")
        except Exception as e:
            logger.debug(f"Broadcast failed (ok on most systems): {e}")

    def discover(self) -> list[dict]:
        """Return all known services."""
        return [asdict(s) for s in self._known_services.values()]

    def start_listener(self):
        """Start listening for other instances (background thread)."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._listen, daemon=True)
        self._thread.start()

    def stop_listener(self):
        self._running = False

    def _listen(self):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('', self.BROADCAST_PORT))
            sock.settimeout(2.0)
            while self._running:
                try:
                    data, addr = sock.recvfrom(4096)
                    if data.startswith(self.MAGIC):
                        info_data = json.loads(data[len(self.MAGIC):])
                        svc = ServiceInfo(**info_data)
                        self._known_services[f"{svc.address}:{svc.port}"] = svc
                except socket.timeout:
                    continue
                except Exception:
                    continue
            sock.close()
        except Exception as e:
            logger.debug(f"Discovery listener error: {e}")

    @property
    def known_count(self) -> int:
        return len(self._known_services)
