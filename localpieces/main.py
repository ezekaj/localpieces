"""App factory - wires all components together into an integrated pipeline.

Every service gets access to the shared components:
- event_bus: all operations emit events with correlation IDs
- profiler: all operations are timed and tracked
- tree_sitter: code parsing for 13 languages
- pattern_matcher: Aho-Corasick security/pattern detection
- flann_index: approximate nearest neighbor search

Data flow:
  Asset creation → language detect → tree-sitter → patterns → embed → FAISS + FLANN → events
  Clipboard capture → same pipeline + deduplication
  OCR → text extraction → code detection → same pipeline
  Search → FAISS + FLANN fusion → tree-sitter enrichment → events
"""
import logging
import socket
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from localpieces.config import STATIC_DIR, PORT, EMBEDDING_DIM
from localpieces.db.engine import get_engine
from localpieces.db.schema import init_schema
from localpieces.db.vector_store import VectorStore
from localpieces.db.snippet_store import SnippetStore
from localpieces.core.embeddings import EmbeddingEngine
from localpieces.core.events import EventBus, AppState
from localpieces.core.plugins import PluginManager
from localpieces.core.discovery import DiscoveryService, ServiceInfo
from localpieces.core.tree_sitter_parser import TreeSitterParser
from localpieces.core.pattern_matcher import CodePatternDetector
from localpieces.core.flann_index import FLANNIndex
from localpieces.core.profiler import Profiler
from localpieces.core.onnx_engine import ONNXEngine
from localpieces.core.ocr import OCRJobQueue
from localpieces.monitoring.clipboard_monitor import ClipboardMonitor
from localpieces.monitoring.focus_monitor import FocusMonitor
from localpieces.monitoring.resource_monitor import ResourceMonitor
from localpieces.monitoring.screen_monitor import ScreenMonitor
from localpieces.services.clipboard_service import ClipboardService
from localpieces.services.search_service import SearchService
from localpieces.services.asset_service import AssetService
from localpieces.services.vision_service import VisionService
from localpieces.services.chat_service import ChatService
from localpieces.services.import_export_service import ImportExportService
from localpieces.services.launch_agent import LaunchAgentService
from localpieces.services.url_handler import URLHandler
from localpieces.api.routes import router, set_app_state

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("localpieces")


def _get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _get_meta(engine, key: str, default: str = "") -> str:
    """Read a value from the meta table."""
    row = engine.fetchone("SELECT value FROM meta WHERE key=?", (key,))
    return row["value"] if row else default


def _set_meta(engine, key: str, value: str):
    """Write a value to the meta table (upsert)."""
    engine.execute(
        "INSERT INTO meta (key, value, updated_at) VALUES (?, ?, datetime('now')) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
        (key, value),
    )
    engine.commit()


def create_app() -> FastAPI:
    # ═══ Initialize core components ═══
    engine = get_engine()
    init_schema(engine)

    embedding_engine = EmbeddingEngine()
    snippet_store = SnippetStore(engine)

    # Use persisted embedding dim if available (avoids 384/768 mismatch on startup)
    persisted_dim = _get_meta(engine, "embedding_dim")
    initial_dim = int(persisted_dim) if persisted_dim else EMBEDDING_DIM
    vector_store = VectorStore(engine, dim=initial_dim)

    # ═══ Shared intelligence components ═══
    event_bus = EventBus()
    app_state = AppState(event_bus)
    profiler = Profiler()
    tree_sitter = TreeSitterParser()
    pattern_matcher = CodePatternDetector()
    flann_index = FLANNIndex()

    # Log shared component status
    logger.info(f"Tree-sitter: {'available' if tree_sitter.available else 'unavailable'}")
    logger.info(f"Pattern matcher: {pattern_matcher.get_status()}")
    logger.info(f"FLANN: {'available' if flann_index.available else 'unavailable'}")

    plugin_manager = PluginManager()
    discovery_service = DiscoveryService(ServiceInfo(
        name="localpieces",
        address=_get_local_ip(),
        port=PORT,
    ))

    # ═══ Services (with shared deps wired in) ═══
    asset_service = AssetService(snippet_store, vector_store, embedding_engine)
    asset_service.event_bus = event_bus
    asset_service.profiler = profiler
    asset_service.tree_sitter = tree_sitter
    asset_service.pattern_matcher = pattern_matcher
    asset_service.flann_index = flann_index

    search_service = SearchService(snippet_store, vector_store, embedding_engine)
    search_service.event_bus = event_bus
    search_service.profiler = profiler
    search_service.tree_sitter = tree_sitter
    search_service.flann_index = flann_index

    clipboard_service = ClipboardService(engine, snippet_store, vector_store, embedding_engine)
    clipboard_service.event_bus = event_bus
    clipboard_service.profiler = profiler
    clipboard_service.tree_sitter = tree_sitter
    clipboard_service.pattern_matcher = pattern_matcher
    clipboard_service.flann_index = flann_index

    vision_service = VisionService(asset_service)
    vision_service.event_bus = event_bus
    vision_service.profiler = profiler

    chat_service = ChatService(search_service, engine)
    chat_service.event_bus = event_bus
    chat_service.profiler = profiler
    chat_service.tree_sitter = tree_sitter
    chat_service.pattern_matcher = pattern_matcher
    chat_service.asset_service = asset_service

    import_export_service = ImportExportService(asset_service)

    # ═══ Additional services ═══
    launch_agent = LaunchAgentService(port=PORT)
    url_handler = URLHandler(base_url=f"http://127.0.0.1:{PORT}")
    onnx_engine = ONNXEngine()
    ocr_queue = OCRJobQueue()

    # ═══ Monitors ═══
    focus_monitor = FocusMonitor()
    resource_monitor = ResourceMonitor()
    clipboard_monitor = ClipboardMonitor(on_new_clip=clipboard_service.process_clip)
    screen_monitor = ScreenMonitor(interval=30)

    # Wire monitors into chat so it sees what the user does
    chat_service.focus_monitor = focus_monitor
    chat_service.clipboard_monitor = clipboard_monitor
    chat_service.clipboard_service = clipboard_service
    chat_service.screen_monitor = screen_monitor

    # ═══ Event bus metadata extractor ═══
    # Auto-adds system context to every event
    def _enrich_event(event_name: str, data: dict) -> dict:
        return {"_system": "localpieces", "_port": PORT}
    event_bus.add_metadata_extractor(_enrich_event)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Starting LocalPieces...")
        # Pre-load embedding model
        embedding_engine.embed("warmup")
        actual_dim = embedding_engine.dim
        logger.info(f"Embedding backend: {embedding_engine.backend} (dim={actual_dim})")

        # Persist the detected dimension for future startups
        _set_meta(engine, "embedding_dim", str(actual_dim))

        # Rebuild FAISS only if dimension changed
        nonlocal vector_store
        if vector_store.dim != actual_dim:
            logger.info(f"Dimension changed {vector_store.dim} → {actual_dim}, rebuilding vector store")
            vector_store = VectorStore(engine, dim=actual_dim)
            asset_service.vectors = vector_store
            search_service.vectors = vector_store
            clipboard_service.vectors = vector_store

        # Auto-reembed if vectors are missing (dimension migration)
        snippet_count = snippet_store.count()
        vec_count = vector_store.count
        if snippet_count > 0 and vec_count == 0:
            logger.info(f"No vectors loaded ({snippet_count} snippets exist), auto-reembedding...")
            all_snippets = snippet_store.list_all(limit=10000)
            texts = [s["content"] for s in all_snippets]
            ids = [s["id"] for s in all_snippets]
            # Batch embed
            if texts:
                # Clear old vectors with wrong dimensions
                engine.execute("DELETE FROM vectors")
                engine.commit()
                embeddings = embedding_engine.embed_batch(texts)
                for i, (sid, emb) in enumerate(zip(ids, embeddings)):
                    vector_store.add(sid, emb)
                vector_store.save()  # Persist immediately so kill -9 doesn't lose vectors
                logger.info(f"Auto-reembedded {len(ids)} assets")

        # Build FLANN index from existing vectors
        if flann_index.available:
            all_vecs = vector_store.get_all_vectors()
            if all_vecs:
                flann_index.build(all_vecs)
                logger.info(f"FLANN index built: {flann_index.size} vectors")

        # Start monitors
        focus_monitor.start()
        resource_monitor.start()
        ocr_queue.start()
        screen_monitor.start(interval=30, diff_only=True)
        clipboard_monitor.start()
        discovery_service.start_listener()
        logger.info("Screen monitor started (every 30s, diff-triggered)")

        # Set initial app state
        app_state.set("status", "running")
        app_state.set("port", PORT)
        app_state.set("embedding_backend", embedding_engine.backend)
        app_state.set("tree_sitter_languages", tree_sitter.supported_languages() if tree_sitter.available else [])
        app_state.set("flann_vectors", flann_index.size)

        event_bus.emit("system_started", {
            "port": PORT,
            "embedding_backend": embedding_engine.backend,
            "tree_sitter_languages": len(tree_sitter.supported_languages()) if tree_sitter.available else 0,
            "flann_vectors": flann_index.size,
            "faiss_vectors": vector_store.count,
        })
        logger.info(f"LocalPieces ready at http://127.0.0.1:{PORT}/ui")
        yield

        # Shutdown
        logger.info("Shutting down...")
        event_bus.emit("system_stopping", {})
        clipboard_monitor.stop()
        focus_monitor.stop()
        resource_monitor.stop()
        screen_monitor.stop()
        ocr_queue.stop()
        discovery_service.stop_listener()
        vector_store.save()
        engine.close()
        logger.info("Goodbye!")

    app = FastAPI(
        title="LocalPieces",
        description="Local Pieces OS Clone - AI-powered code snippet manager",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Wire state into routes
    set_app_state({
        "asset_service": asset_service,
        "search_service": search_service,
        "clipboard_service": clipboard_service,
        "vision_service": vision_service,
        "clipboard_monitor": clipboard_monitor,
        "focus_monitor": focus_monitor,
        "resource_monitor": resource_monitor,
        "embedding_engine": embedding_engine,
        "chat_service": chat_service,
        "event_bus": event_bus,
        "app_state": app_state,
        "plugin_manager": plugin_manager,
        "discovery_service": discovery_service,
        "import_export_service": import_export_service,
        "screen_monitor": screen_monitor,
        "launch_agent": launch_agent,
        "url_handler": url_handler,
        "onnx_engine": onnx_engine,
        "ocr_queue": ocr_queue,
        "flann_index": flann_index,
        "profiler": profiler,
        "vector_store": vector_store,
        "tree_sitter": tree_sitter,
        "pattern_matcher": pattern_matcher,
    })

    # Mount routes and static
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return app
