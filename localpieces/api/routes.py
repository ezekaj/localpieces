"""FastAPI routes."""
from __future__ import annotations
import asyncio
import json
import logging
from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse, PlainTextResponse
from sse_starlette.sse import EventSourceResponse
from localpieces.models.schemas import (
    AssetCreate, AssetUpdate, SearchQuery, SearchResponse,
    AssetResponse, HealthResponse, ClipboardToggle,
    SnippetExtractRequest, ImportRequest,
)
from localpieces.config import STATIC_DIR
from localpieces import __version__

logger = logging.getLogger(__name__)

router = APIRouter()

# These get set by the app factory
_app_state = {}


def set_app_state(state: dict):
    _app_state.update(state)


def _get(key):
    if key not in _app_state:
        raise HTTPException(500, f"Service '{key}' not initialized")
    return _app_state[key]


# ─── Assets ───────────────────────────────────────────────

@router.post("/assets", response_model=AssetResponse, tags=["assets"])
async def create_asset(body: AssetCreate):
    asset = _get("asset_service").create_asset(
        content=body.content,
        title=body.title,
        language=body.language,
        asset_type=body.asset_type.value if body.asset_type else "",
        tags=body.tags,
        annotation=body.annotation,
    )
    _push_event("asset_created", asset)
    return asset


@router.get("/assets", tags=["assets"])
async def list_assets(limit: int = 100, offset: int = 0,
                      language: str | None = None, asset_type: str | None = None):
    return _get("asset_service").list_assets(
        limit=limit, offset=offset, language=language, asset_type=asset_type)


@router.get("/assets/{asset_id}", response_model=AssetResponse, tags=["assets"])
async def get_asset(asset_id: str):
    asset = _get("asset_service").get_asset(asset_id)
    if not asset:
        raise HTTPException(404, "Asset not found")
    return asset


@router.put("/assets/{asset_id}", response_model=AssetResponse, tags=["assets"])
async def update_asset(asset_id: str, body: AssetUpdate):
    asset = _get("asset_service").update_asset(asset_id, **body.model_dump(exclude_none=True))
    if not asset:
        raise HTTPException(404, "Asset not found")
    return asset


@router.delete("/assets/{asset_id}", tags=["assets"])
async def delete_asset(asset_id: str):
    success = _get("asset_service").delete_asset(asset_id)
    if not success:
        raise HTTPException(404, "Asset not found")
    return {"deleted": True}


# ─── Search ───────────────────────────────────────────────

@router.post("/search", response_model=SearchResponse, tags=["search"])
async def search(body: SearchQuery):
    results = _get("search_service").search(
        query=body.query,
        top_k=body.top_k,
        threshold=body.threshold,
        language=body.language,
    )
    return SearchResponse(query=body.query, results=results, count=len(results))


# ─── Clipboard ────────────────────────────────────────────

@router.post("/clipboard/toggle", tags=["clipboard"])
async def toggle_clipboard(body: ClipboardToggle):
    monitor = _get("clipboard_monitor")
    if body.enabled:
        monitor.start()
    else:
        monitor.stop()
    return {"enabled": monitor.running}


@router.get("/clipboard/status", tags=["clipboard"])
async def clipboard_status():
    monitor = _get("clipboard_monitor")
    service = _get("clipboard_service")
    return {
        "running": monitor.running,
        "capture_count": service.capture_count,
    }


@router.get("/clipboard/history", tags=["clipboard"])
async def clipboard_history(limit: int = 50):
    return _get("clipboard_service").get_history(limit=limit)


# ─── Chat (Multi-turn RAG via LM Studio) ─────────────────

@router.post("/chat", tags=["chat"])
async def chat(body: dict):
    message = body.get("message", "").strip()
    if not message:
        raise HTTPException(400, "message is required")
    use_context = body.get("use_context", True)
    session_id = body.get("session_id", "default")
    model = body.get("model", "")
    return _get("chat_service").chat(message, session_id=session_id,
                                      use_context=use_context, model=model)


@router.post("/chat/stream", tags=["chat"])
async def chat_stream(body: dict):
    """Stream chat response via SSE (token by token)."""
    from starlette.responses import StreamingResponse
    message = body.get("message", "").strip()
    if not message:
        raise HTTPException(400, "message is required")
    use_context = body.get("use_context", True)
    session_id = body.get("session_id", "default")
    model = body.get("model", "")

    def generate():
        yield from _get("chat_service").chat_stream(
            message, session_id=session_id, use_context=use_context, model=model)

    return StreamingResponse(generate(), media_type="text/event-stream",
                              headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/chat/explain/{snippet_id}", tags=["chat"])
async def explain_snippet(snippet_id: str, body: dict = {}):
    """Stream explanation of a specific snippet."""
    from starlette.responses import StreamingResponse
    session_id = body.get("session_id", "default")
    model = body.get("model", "")

    def generate():
        yield from _get("chat_service").explain_snippet(
            snippet_id, session_id=session_id, model=model)

    return StreamingResponse(generate(), media_type="text/event-stream",
                              headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/chat/history", tags=["chat"])
async def chat_history(session_id: str = "default"):
    """Get conversation history."""
    return _get("chat_service").get_history(session_id)


@router.post("/chat/clear", tags=["chat"])
async def chat_clear(body: dict = {}):
    """Clear conversation history."""
    session_id = body.get("session_id", "default")
    _get("chat_service").clear_history(session_id)
    return {"cleared": True, "session_id": session_id}


@router.get("/chat/sessions", tags=["chat"])
async def chat_sessions():
    """List active chat sessions."""
    return _get("chat_service").list_sessions()


@router.get("/chat/models", tags=["chat"])
async def chat_models():
    """List available LM Studio models."""
    return _get("chat_service").get_models()


@router.get("/chat/memories", tags=["chat"])
async def chat_memories():
    """Get all persistent memories."""
    return _get("chat_service").get_memories()


# ─── Code Intelligence ────────────────────────────────────

@router.post("/code/extract", tags=["code"])
async def extract_snippets(body: SnippetExtractRequest):
    """Extract functions/classes from code using AST."""
    from localpieces.core.code_intel import CodeIntelligence
    ci = CodeIntelligence()
    snippets = ci.extract_snippets(body.code, body.language)
    return {"snippets": snippets, "count": len(snippets)}


@router.post("/code/analyze", tags=["code"])
async def analyze_code(body: SnippetExtractRequest):
    """Analyze code complexity, dependencies, and variables."""
    from localpieces.core.code_intel import CodeIntelligence
    ci = CodeIntelligence()
    metadata = ci.extract_metadata(body.code, body.language)
    return metadata


@router.post("/code/detect-language", tags=["code"])
async def detect_language(body: dict):
    """Detect the programming language of code."""
    from localpieces.core.code_intel import CodeIntelligence
    ci = CodeIntelligence()
    code = body.get("code", "")
    filename = body.get("filename", "")
    lang = ci.detect_language(code, filename)
    return {"language": lang}


# ─── Vision/OCR ───────────────────────────────────────────

@router.post("/vision/ocr", tags=["vision"])
async def ocr_upload(file: UploadFile = File(...)):
    image_bytes = await file.read()
    result = _get("vision_service").process_image(image_bytes, filename=file.filename or "")
    return result


@router.post("/vision/ocr/confidence", tags=["vision"])
async def ocr_confidence(file: UploadFile = File(...)):
    """OCR with per-word confidence scores."""
    image_bytes = await file.read()
    return _get("vision_service").ocr_with_confidence(image_bytes)


@router.post("/vision/faces", tags=["vision"])
async def detect_faces(file: UploadFile = File(...)):
    """Detect faces in image."""
    image_bytes = await file.read()
    return _get("vision_service").detect_faces(image_bytes)


@router.post("/vision/qr", tags=["vision"])
async def detect_qr(file: UploadFile = File(...)):
    """Detect QR codes/barcodes."""
    image_bytes = await file.read()
    return _get("vision_service").detect_qr(image_bytes)


@router.post("/vision/features", tags=["vision"])
async def image_features(file: UploadFile = File(...)):
    """Compute SIFT visual features."""
    image_bytes = await file.read()
    return _get("vision_service").image_features(image_bytes)


# ─── Import/Export ────────────────────────────────────────

@router.get("/export/json", tags=["import_export"])
async def export_json(limit: int = 1000):
    """Export all assets as JSON."""
    return _get("import_export_service").export_json(limit=limit)


@router.get("/export/csv", tags=["import_export"])
async def export_csv(limit: int = 1000):
    """Export all assets as CSV."""
    csv_text = _get("import_export_service").export_csv(limit=limit)
    return PlainTextResponse(csv_text, media_type="text/csv",
                              headers={"Content-Disposition": "attachment; filename=localpieces_export.csv"})


@router.post("/import/json", tags=["import_export"])
async def import_json(body: ImportRequest):
    """Import assets from JSON array."""
    items = [a.model_dump() for a in body.assets]
    return _get("import_export_service").import_json(items)


# ─── Events ──────────────────────────────────────────────

@router.get("/events/history", tags=["events"])
async def event_history(event_name: str | None = None, limit: int = 50):
    """Get event history."""
    return _get("event_bus").get_history(event_name=event_name, limit=limit)


@router.get("/events/handlers", tags=["events"])
async def list_event_handlers():
    """List registered event handlers."""
    return _get("event_bus").list_handlers()


# ─── Plugins ─────────────────────────────────────────────

@router.get("/plugins", tags=["plugins"])
async def list_plugins():
    return _get("plugin_manager").list_plugins()


@router.post("/plugins/{name}/enable", tags=["plugins"])
async def enable_plugin(name: str):
    if not _get("plugin_manager").enable(name):
        raise HTTPException(404, "Plugin not found")
    return {"enabled": True}


@router.post("/plugins/{name}/disable", tags=["plugins"])
async def disable_plugin(name: str):
    if not _get("plugin_manager").disable(name):
        raise HTTPException(404, "Plugin not found")
    return {"enabled": False}


# ─── Discovery ───────────────────────────────────────────

@router.get("/discovery/services", tags=["discovery"])
async def discover_services():
    """List known LocalPieces instances on the network."""
    return _get("discovery_service").discover()


@router.post("/discovery/broadcast", tags=["discovery"])
async def broadcast_self():
    """Broadcast this instance to the network."""
    _get("discovery_service").register_self()
    return {"broadcast": True}


# ─── Screen Monitor (Qwen VL) ─────────────────────────────

@router.post("/screen/capture", tags=["screen"])
async def screen_capture(body: dict = {}):
    """Capture screenshot and analyze with Qwen 3 VL."""
    prompt = body.get("prompt", "")
    result = _get("screen_monitor").capture_and_analyze(prompt)
    _push_event("screen_analyzed", result)
    return result


@router.post("/screen/diff", tags=["screen"])
async def screen_diff():
    """Capture screenshot and return only the diff info."""
    return _get("screen_monitor").capture_diff_only()


@router.post("/screen/start", tags=["screen"])
async def screen_start(body: dict = {}):
    """Start live screen monitoring."""
    interval = body.get("interval", 30)
    diff_only = body.get("diff_only", False)
    monitor = _get("screen_monitor")

    def on_analysis(result):
        _push_event("screen_analyzed", result)

    monitor.start(interval=interval, on_analysis=on_analysis, diff_only=diff_only)
    return {"running": True, "interval": interval, "diff_only": diff_only}


@router.post("/screen/stop", tags=["screen"])
async def screen_stop():
    """Stop live screen monitoring."""
    _get("screen_monitor").stop()
    return {"running": False}


@router.get("/screen/status", tags=["screen"])
async def screen_status():
    """Get screen monitor status and last analysis."""
    return _get("screen_monitor").get_status()


@router.get("/screen/history", tags=["screen"])
async def screen_history(limit: int = 20):
    """Get screen analysis history."""
    history = _get("screen_monitor").history
    return history[-limit:]


# ─── OCR Job Queue ────────────────────────────────────────

@router.post("/ocr/jobs", tags=["ocr"])
async def submit_ocr_job(file: UploadFile = File(...), job_type: str = "text",
                          lang: str = "eng"):
    """Submit an OCR job to the queue."""
    image_bytes = await file.read()
    job_id = _get("ocr_queue").submit_job(image_bytes, job_type=job_type, lang=lang)
    return {"job_id": job_id, "status": "queued"}


@router.get("/ocr/jobs/{job_id}", tags=["ocr"])
async def get_ocr_job(job_id: str):
    """Get OCR job status and result."""
    job = _get("ocr_queue").get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@router.get("/ocr/jobs", tags=["ocr"])
async def list_ocr_jobs(limit: int = 20):
    """List OCR jobs."""
    return _get("ocr_queue").list_jobs(limit=limit)


@router.post("/ocr/stitch", tags=["ocr"])
async def stitch_ocr_results(body: dict):
    """Stitch results from multiple OCR jobs."""
    job_ids = body.get("job_ids", [])
    return {"text": _get("ocr_queue").stitch_results(job_ids)}


# ─── Focus / App Tracking ─────────────────────────────────

@router.get("/focus/durations", tags=["focus"])
async def focus_durations():
    """Get time spent per app."""
    return _get("focus_monitor").get_app_durations()


@router.get("/focus/top-apps", tags=["focus"])
async def focus_top_apps(limit: int = 10):
    """Get top apps by usage time."""
    return _get("focus_monitor").get_top_apps(limit=limit)


@router.get("/focus/history", tags=["focus"])
async def focus_history(start: str | None = None, end: str | None = None):
    """Get focus events in a time range."""
    return _get("focus_monitor").get_events_in_range(start, end)


# ─── ONNX Engine ──────────────────────────────────────────

@router.get("/onnx/status", tags=["onnx"])
async def onnx_status():
    """Get ONNX engine status."""
    return _get("onnx_engine").get_status()


@router.get("/onnx/models", tags=["onnx"])
async def onnx_models():
    """List loaded ONNX models."""
    return _get("onnx_engine").list_models()


@router.post("/onnx/load", tags=["onnx"])
async def onnx_load(body: dict):
    """Load an ONNX model."""
    name = body.get("name", "")
    path = body.get("path", "")
    if not name or not path:
        raise HTTPException(400, "name and path required")
    success = _get("onnx_engine").load_model(name, path)
    return {"loaded": success, "name": name}


@router.post("/onnx/unload/{name}", tags=["onnx"])
async def onnx_unload(name: str):
    """Unload an ONNX model."""
    return {"unloaded": _get("onnx_engine").unload_model(name)}


# ─── LaunchAgent ──────────────────────────────────────────

@router.get("/launchagent/status", tags=["launchagent"])
async def launchagent_status():
    """Get LaunchAgent status."""
    return _get("launch_agent").get_status()


@router.post("/launchagent/install", tags=["launchagent"])
async def launchagent_install():
    """Install LaunchAgent for auto-start."""
    return _get("launch_agent").install()


@router.post("/launchagent/uninstall", tags=["launchagent"])
async def launchagent_uninstall():
    """Uninstall LaunchAgent."""
    return _get("launch_agent").uninstall()


@router.post("/launchagent/load", tags=["launchagent"])
async def launchagent_load():
    """Load (enable) LaunchAgent."""
    return _get("launch_agent").load()


@router.post("/launchagent/unload", tags=["launchagent"])
async def launchagent_unload():
    """Unload (disable) LaunchAgent."""
    return _get("launch_agent").unload()


# ─── URL Handler ──────────────────────────────────────────

@router.post("/url/handle", tags=["url"])
async def handle_url(body: dict):
    """Handle a pieces:// URL."""
    url = body.get("url", "")
    if not url:
        raise HTTPException(400, "url required")
    return _get("url_handler").handle(url)


@router.post("/url/build", tags=["url"])
async def build_url(body: dict):
    """Build a pieces:// URL."""
    action = body.get("action", "")
    path = body.get("path", [])
    params = body.get("params", {})
    return {"url": _get("url_handler").build_url(action, path, params)}


# ─── Code Tiling ──────────────────────────────────────────

@router.post("/code/tile", tags=["code"])
async def tile_code(body: dict):
    """Tile code into syntax-aware chunks for embedding."""
    from localpieces.core.snippetizer import SyntaxAwareTiler
    code = body.get("code", "")
    language = body.get("language", "python")
    tiler = SyntaxAwareTiler()
    tiles = tiler.tile(code, language)
    return {"tiles": tiles, "count": len(tiles)}


# ─── Vision extras ────────────────────────────────────────

@router.post("/vision/aruco", tags=["vision"])
async def detect_aruco(file: UploadFile = File(...)):
    """Detect ArUco markers in image."""
    image_bytes = await file.read()
    return _get("vision_service").detect_aruco(image_bytes)


@router.post("/vision/webp/convert", tags=["vision"])
async def convert_to_webp(file: UploadFile = File(...), quality: int = 80):
    """Convert image to WebP format."""
    image_bytes = await file.read()
    result = _get("vision_service").convert_to_webp(image_bytes, quality=quality)
    if not result:
        raise HTTPException(500, "Conversion failed")
    return {"size_bytes": len(result), "format": "webp"}


# ─── Resource Limits ──────────────────────────────────────

# ─── Tree-sitter AST Parsing ─────────────────────────────

@router.post("/code/parse", tags=["code"])
async def parse_ast(body: dict):
    """Parse code into AST using tree-sitter."""
    from localpieces.core.tree_sitter_parser import TreeSitterParser
    code = body.get("code", "")
    language = body.get("language", "python")
    parser = TreeSitterParser()
    ast = parser.parse(code, language)
    if ast is None:
        raise HTTPException(400, f"Failed to parse {language} (grammar may not be available)")
    return {"language": language, "ast": ast}


@router.post("/code/definitions", tags=["code"])
async def extract_definitions(body: dict):
    """Extract function/class/type definitions using tree-sitter."""
    from localpieces.core.tree_sitter_parser import TreeSitterParser
    code = body.get("code", "")
    language = body.get("language", "python")
    parser = TreeSitterParser()
    defs = parser.extract_definitions(code, language)
    return {"definitions": defs, "count": len(defs), "language": language}


@router.post("/code/imports", tags=["code"])
async def extract_imports(body: dict):
    """Extract import statements using tree-sitter."""
    from localpieces.core.tree_sitter_parser import TreeSitterParser
    code = body.get("code", "")
    language = body.get("language", "python")
    parser = TreeSitterParser()
    imports = parser.extract_imports(code, language)
    return {"imports": imports, "count": len(imports), "language": language}


@router.post("/code/node-count", tags=["code"])
async def ast_node_count(body: dict):
    """Count AST node types in code."""
    from localpieces.core.tree_sitter_parser import TreeSitterParser
    code = body.get("code", "")
    language = body.get("language", "python")
    parser = TreeSitterParser()
    counts = parser.get_node_count(code, language)
    return {"counts": counts, "total": sum(counts.values()), "language": language}


@router.get("/code/languages", tags=["code"])
async def supported_languages():
    """List supported tree-sitter languages."""
    from localpieces.core.tree_sitter_parser import TreeSitterParser
    parser = TreeSitterParser()
    return {"languages": parser.supported_languages(), "available": parser.available}


# ─── Pattern Matching (Aho-Corasick) ─────────────────────

@router.post("/code/patterns", tags=["code"])
async def detect_patterns(body: dict):
    """Detect code patterns (security issues, complexity, anti-patterns)."""
    from localpieces.core.pattern_matcher import CodePatternDetector
    code = body.get("code", "")
    categories = body.get("categories", None)
    detector = CodePatternDetector()
    return detector.detect_summary(code) if not categories else {
        "matches": detector.detect(code, categories=categories),
    }


@router.post("/code/security-scan", tags=["code"])
async def security_scan(body: dict):
    """Scan code for security issues using Aho-Corasick + regex."""
    from localpieces.core.pattern_matcher import CodePatternDetector
    code = body.get("code", "")
    detector = CodePatternDetector()
    matches = detector.detect(code, categories=["security"])
    high = [m for m in matches if m.get("severity") == "high"]
    medium = [m for m in matches if m.get("severity") == "medium"]
    low = [m for m in matches if m.get("severity") in ("low", "info")]
    return {
        "total": len(matches),
        "high": len(high),
        "medium": len(medium),
        "low": len(low),
        "issues": matches,
    }


# ─── FLANN Approximate NN ────────────────────────────────

@router.get("/flann/status", tags=["flann"])
async def flann_status():
    """Get FLANN index status."""
    return _get("flann_index").get_status()


@router.post("/flann/build", tags=["flann"])
async def flann_build(body: dict):
    """Build FLANN index from current vectors."""
    index_type = body.get("index_type", "kdtree")
    # Get vectors from vector store
    vs = _get("vector_store")
    flann = _get("flann_index")
    vectors = vs.get_all_vectors()
    if not vectors:
        raise HTTPException(400, "No vectors to build index from")
    success = flann.build(vectors, index_type=index_type)
    return {"built": success, "vector_count": flann.size, "index_type": index_type}


@router.post("/flann/search", tags=["flann"])
async def flann_search(body: dict):
    """Search FLANN index."""
    query = body.get("query", "")
    k = body.get("k", 10)
    if not query:
        raise HTTPException(400, "query required")
    # Embed the query
    emb = _get("embedding_engine")
    vec = emb.embed(query)
    results = _get("flann_index").search(vec, k=k)
    return {"results": results, "count": len(results)}


# ─── Advanced OCR ─────────────────────────────────────────

@router.post("/ocr/layout", tags=["ocr"])
async def ocr_layout(file: UploadFile = File(...), lang: str = "eng"):
    """OCR with page layout analysis (blocks, paragraphs, lines)."""
    image_bytes = await file.read()
    from localpieces.core.ocr import OCREngine
    engine = OCREngine()
    return engine.layout_analysis(image_bytes, lang=lang)


@router.post("/ocr/enhanced", tags=["ocr"])
async def ocr_enhanced(file: UploadFile = File(...), lang: str = "eng"):
    """Enhanced OCR with multiple preprocessing pipelines."""
    image_bytes = await file.read()
    from localpieces.core.ocr import OCREngine
    engine = OCREngine()
    return engine.enhanced_extract(image_bytes, lang=lang)


# ─── Advanced Vision ──────────────────────────────────────

@router.post("/vision/edges", tags=["vision"])
async def canny_edges(file: UploadFile = File(...), low: int = 50, high: int = 150):
    """Canny edge detection."""
    image_bytes = await file.read()
    return _get("vision_service").vision.canny_edges(image_bytes, low=low, high=high)


@router.post("/vision/morphology", tags=["vision"])
async def morphological_ops(file: UploadFile = File(...), operation: str = "dilate",
                             kernel_size: int = 5, iterations: int = 1):
    """Morphological operations (erode, dilate, open, close, gradient, tophat, blackhat)."""
    image_bytes = await file.read()
    return _get("vision_service").vision.morphological_ops(
        image_bytes, operation=operation, kernel_size=kernel_size, iterations=iterations)


@router.post("/vision/components", tags=["vision"])
async def connected_components(file: UploadFile = File(...), threshold: int = 127):
    """Connected component analysis (blob detection)."""
    image_bytes = await file.read()
    return _get("vision_service").vision.connected_components(image_bytes, threshold=threshold)


@router.post("/vision/colorspace", tags=["vision"])
async def color_space(file: UploadFile = File(...), target: str = "hsv"):
    """Color space conversion with stats (hsv, lab, gray, yuv)."""
    image_bytes = await file.read()
    return _get("vision_service").vision.color_space_convert(image_bytes, target=target)


# ─── Profiler ─────────────────────────────────────────────

@router.get("/profiler/report", tags=["profiler"])
async def profiler_report():
    """Get performance profiling report."""
    return _get("profiler").get_report()


@router.get("/profiler/timers", tags=["profiler"])
async def timer_stats():
    """Get timer statistics."""
    from localpieces.core.profiler import Timer
    return Timer.get_stats()


@router.get("/profiler/status", tags=["profiler"])
async def profiler_status():
    """Get profiler status."""
    return _get("profiler").get_status()


@router.post("/profiler/reset", tags=["profiler"])
async def profiler_reset():
    """Reset profiling data."""
    _get("profiler").reset()
    from localpieces.core.profiler import Timer
    Timer.reset()
    return {"reset": True}


# ─── Event Bus Enhanced ───────────────────────────────────

@router.get("/events/counts", tags=["events"])
async def event_counts():
    """Get event type counts."""
    return _get("event_bus").get_event_counts()


@router.get("/events/rate", tags=["events"])
async def event_rate(window: float = 60.0):
    """Get event rates (events/sec) in time window."""
    return _get("event_bus").get_event_rate(window_seconds=window)


@router.get("/events/correlated/{correlation_id}", tags=["events"])
async def correlated_events(correlation_id: str):
    """Get all events with the same correlation ID."""
    return _get("event_bus").get_correlated(correlation_id)


# ─── Batch Processing ────────────────────────────────────

@router.post("/batch/embed", tags=["batch"])
async def batch_embed(body: dict):
    """Batch embed multiple texts in parallel."""
    texts = body.get("texts", [])
    if not texts:
        raise HTTPException(400, "texts array required")
    emb = _get("embedding_engine")
    from localpieces.core.profiler import Timer
    with Timer("batch_embed"):
        vectors = emb.embed_batch(texts)
    dim = len(vectors[0]) if len(vectors) > 0 else 0
    return {"count": len(vectors), "dimension": dim}


@router.post("/batch/analyze", tags=["batch"])
async def batch_analyze(body: dict):
    """Batch analyze multiple code snippets."""
    snippets = body.get("snippets", [])
    if not snippets:
        raise HTTPException(400, "snippets array required")
    from localpieces.core.code_intel import CodeIntelligence
    from localpieces.core.profiler import BatchProcessor
    ci = CodeIntelligence()
    processor = BatchProcessor(max_workers=4)

    def analyze_one(item):
        code = item.get("code", "")
        lang = item.get("language", "")
        return ci.extract_metadata(code, lang)

    results = processor.map(analyze_one, snippets)
    return {"results": results, "count": len(results)}


# ─── Resource Limits ──────────────────────────────────────

@router.get("/system/limits", tags=["system"])
async def resource_limits():
    """Get process resource limits."""
    from localpieces.monitoring.resource_monitor import ResourceLimits
    rl = ResourceLimits()
    return {
        "limits": rl.get_limits(),
        "process": rl.get_process_info(),
        "open_fds": rl.get_open_fds(),
    }


# ─── System ───────────────────────────────────────────────

@router.get("/system/health", tags=["system"])
async def health():
    stats = _get("asset_service").get_stats()
    emb = _get("embedding_engine")
    vs = _get("vision_service")
    return {
        "status": "ok",
        "version": __version__,
        "total_assets": stats["total_assets"],
        "total_vectors": stats["total_vectors"],
        "assets_by_type": stats.get("by_type", {}),
        "clipboard_running": _get("clipboard_monitor").running,
        "ocr_available": vs.get_status()["ocr_available"],
        "vision_available": vs.get_status().get("vision_available", False),
        "embedding_backend": emb.backend,
        "embedding_dim": emb.dim,
        "plugins": _get("plugin_manager").count,
        "discovery_peers": _get("discovery_service").known_count,
    }


@router.get("/system/resources", tags=["system"])
async def resources():
    return _get("resource_monitor").get_status()


@router.get("/system/focus", tags=["system"])
async def focus():
    return _get("focus_monitor").get_status()


@router.get("/system/state", tags=["system"])
async def app_state():
    """Get application state."""
    return _get("app_state").all()


# ─── SSE Events ───────────────────────────────────────────

_event_queues: list[asyncio.Queue] = []


def _push_event(event_type: str, data: dict):
    # Push to SSE queues
    for q in list(_event_queues):
        try:
            q.put_nowait({"event": event_type, "data": json.dumps(data, default=str)})
        except asyncio.QueueFull:
            pass
    # Push to event bus
    if "event_bus" in _app_state:
        _app_state["event_bus"].emit(event_type, data)


@router.get("/events", tags=["events"])
async def events():
    """Server-Sent Events stream for real-time updates."""
    queue: asyncio.Queue = asyncio.Queue(maxsize=100)
    _event_queues.append(queue)

    async def event_generator():
        try:
            while True:
                msg = await queue.get()
                yield msg
        except asyncio.CancelledError:
            pass
        finally:
            try:
                _event_queues.remove(queue)
            except ValueError:
                pass

    return EventSourceResponse(event_generator())


# ─── UI ───────────────────────────────────────────────────

@router.get("/", response_class=HTMLResponse, include_in_schema=False)
@router.get("/ui", response_class=HTMLResponse, tags=["ui"])
async def ui():
    index_path = STATIC_DIR / "index.html"
    return FileResponse(str(index_path), media_type="text/html")
