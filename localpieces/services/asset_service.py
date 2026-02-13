"""Asset service - CRUD + embedding lifecycle + full intelligence pipeline.

Integrates: embeddings, tree-sitter, pattern matching, FLANN, event bus, profiler.
"""
from __future__ import annotations
import logging
import time
import uuid
from localpieces.db.snippet_store import SnippetStore
from localpieces.db.vector_store import VectorStore
from localpieces.core.embeddings import EmbeddingEngine
from localpieces.core.code_intel import CodeIntelligence
from localpieces.core.wpe import segment_and_embed
from localpieces.config import DEDUP_THRESHOLD

logger = logging.getLogger(__name__)


class AssetService:
    """Manages snippet assets with full intelligence pipeline.

    On create/update, every asset goes through:
    1. Language detection (CodeIntelligence)
    2. Complexity analysis (CodeIntelligence)
    3. Tree-sitter AST parsing → definitions, imports
    4. Aho-Corasick pattern detection → security issues
    5. Embedding generation (LM Studio / Jina / ONNX)
    6. FAISS vector indexing
    7. FLANN index rebuild (if available)
    8. Event emission with correlation ID
    9. Profiling of operation timing
    """

    def __init__(self, snippet_store: SnippetStore, vector_store: VectorStore,
                 embedding_engine: EmbeddingEngine):
        self.snippets = snippet_store
        self.vectors = vector_store
        self.embeddings = embedding_engine
        self.code_intel = CodeIntelligence()

        # These get wired in by main.py after construction
        self.event_bus = None
        self.profiler = None
        self.flann_index = None
        self.tree_sitter = None
        self.pattern_matcher = None

    def create_asset(self, content: str, title: str = "", language: str = "",
                     asset_type: str = "", tags: list[str] | None = None,
                     annotation: str = "") -> dict:
        """Create a new asset with full intelligence pipeline."""
        t0 = time.perf_counter()
        correlation_id = str(uuid.uuid4())[:12]

        # ── 1. Language detection ──
        if not language:
            language = self.code_intel.detect_language(content)

        if not asset_type:
            asset_type = self.code_intel.detect_asset_type(content, language)

        if not title:
            title = content.split("\n")[0][:80].strip() or "Untitled"

        # ── 2. Complexity analysis ──
        complexity = self.code_intel.analyze_complexity(content, language)
        deps = []
        if language == "python":
            deps = self.code_intel._extract_python_deps(content)

        # ── 3. Tree-sitter AST parsing ──
        definitions = []
        imports = []
        if self.tree_sitter and self.tree_sitter.available:
            try:
                definitions = self.tree_sitter.extract_definitions(content, language)
                imports = self.tree_sitter.extract_imports(content, language)
            except Exception as e:
                logger.debug(f"Tree-sitter failed for {language}: {e}")

        # ── 4. Pattern detection ──
        security_issues = []
        pattern_summary = {}
        if self.pattern_matcher:
            try:
                pattern_summary = self.pattern_matcher.detect_summary(content)
                security_issues = [
                    m for m in pattern_summary.get("matches", [])
                    if m.get("category") == "security"
                ]
            except Exception as e:
                logger.debug(f"Pattern detection failed: {e}")

        # ── Store snippet with enriched metadata ──
        snippet = self.snippets.create(
            content=content,
            title=title,
            language=language,
            asset_type=asset_type,
            source="manual",
            tags=tags,
            annotation=annotation,
            complexity_score=complexity.get("complexity_score", 0),
            dependencies=deps,
        )

        # ── 5. Embedding (WPE pipeline for long content) ──
        embedding = segment_and_embed(
            content, self.embeddings,
            tree_sitter=self.tree_sitter, language=language,
        )

        # ── 5b. Deduplication check ──
        similar = self.vectors.search(embedding, top_k=1)
        duplicate_of = None
        for sid, score in similar:
            if score >= DEDUP_THRESHOLD:
                duplicate_of = sid
                logger.info(f"Near-duplicate detected (score={score:.3f}, existing={sid})")
                break

        # ── 6. FAISS indexing ──
        self.vectors.add(snippet["id"], embedding)

        # ── Enrich response with analysis results ──
        snippet["analysis"] = {
            "definitions": len(definitions),
            "imports": len(imports),
            "security_issues": len(security_issues),
            "pattern_matches": pattern_summary.get("total_matches", 0),
            "complexity": complexity,
            "duplicate_of": duplicate_of,
        }
        if definitions:
            snippet["definitions"] = [
                {"name": d["name"], "type": d["type"],
                 "start_line": d["start_line"], "end_line": d["end_line"]}
                for d in definitions[:20]
            ]
        if security_issues:
            snippet["security_issues"] = [
                {"label": s["label"], "severity": s.get("severity", "info"),
                 "line": s.get("line", 0), "pattern": s["pattern"]}
                for s in security_issues[:20]
            ]

        # ── 7. FLANN rebuild ──
        if self.flann_index and self.flann_index.available:
            try:
                self.flann_index.add_vector(snippet["id"], embedding.tolist())
            except Exception:
                pass

        elapsed_ms = (time.perf_counter() - t0) * 1000

        # ── 8. Event emission ──
        if self.event_bus:
            self.event_bus.emit("asset_created", {
                "id": snippet["id"],
                "title": title,
                "language": language,
                "asset_type": asset_type,
                "definitions": len(definitions),
                "imports": len(imports),
                "security_issues": len(security_issues),
                "complexity_score": complexity.get("complexity_score", 0),
                "elapsed_ms": round(elapsed_ms, 1),
            }, correlation_id=correlation_id)

        # ── 9. Profiling ──
        if self.profiler:
            self.profiler.record("asset_create", elapsed_ms, {
                "language": language, "content_len": len(content),
                "definitions": len(definitions), "security_issues": len(security_issues),
            })

        logger.info(
            f"Created asset: {snippet['id']} ({asset_type}/{language}) "
            f"[{len(definitions)} defs, {len(security_issues)} sec issues, "
            f"{elapsed_ms:.0f}ms]"
        )
        return snippet

    def get_asset(self, asset_id: str) -> dict | None:
        return self.snippets.get(asset_id)

    def list_assets(self, limit: int = 100, offset: int = 0,
                    language: str | None = None, asset_type: str | None = None) -> list[dict]:
        return self.snippets.list_all(limit=limit, offset=offset,
                                       language=language, asset_type=asset_type)

    def update_asset(self, asset_id: str, **kwargs) -> dict | None:
        """Update asset. Re-embeds and re-analyzes if content changes."""
        t0 = time.perf_counter()
        snippet = self.snippets.update(asset_id, **kwargs)
        if snippet and "content" in kwargs:
            content = snippet["content"]
            lang = snippet.get("language", "plain_text")

            # Re-embed (WPE pipeline)
            self.vectors.remove(asset_id)
            embedding = segment_and_embed(
                content, self.embeddings,
                tree_sitter=self.tree_sitter, language=lang,
            )
            self.vectors.add(asset_id, embedding)

            # Re-analyze complexity
            complexity = self.code_intel.analyze_complexity(content, lang)
            self.snippets.update(asset_id, complexity_score=complexity["complexity_score"])

            # Re-analyze with tree-sitter
            definitions = []
            if self.tree_sitter and self.tree_sitter.available:
                try:
                    definitions = self.tree_sitter.extract_definitions(content, lang)
                except Exception:
                    pass

            # Re-scan patterns
            security_issues = []
            if self.pattern_matcher:
                try:
                    matches = self.pattern_matcher.detect(content, categories=["security"])
                    security_issues = matches
                except Exception:
                    pass

            # Update FLANN
            if self.flann_index and self.flann_index.available:
                try:
                    self.flann_index.remove_vector(asset_id)
                    self.flann_index.add_vector(asset_id, embedding.tolist())
                except Exception:
                    pass

            elapsed_ms = (time.perf_counter() - t0) * 1000

            if self.event_bus:
                self.event_bus.emit("asset_updated", {
                    "id": asset_id, "language": lang,
                    "definitions": len(definitions),
                    "security_issues": len(security_issues),
                    "elapsed_ms": round(elapsed_ms, 1),
                })

            if self.profiler:
                self.profiler.record("asset_update", elapsed_ms, {"language": lang})

            logger.info(f"Re-embedded asset: {asset_id} [{elapsed_ms:.0f}ms]")
        return snippet

    def delete_asset(self, asset_id: str) -> bool:
        """Delete asset and its vectors."""
        success = self.snippets.delete(asset_id)
        if success:
            self.vectors.remove(asset_id)

            if self.flann_index and self.flann_index.available:
                try:
                    self.flann_index.remove_vector(asset_id)
                except Exception:
                    pass

            if self.event_bus:
                self.event_bus.emit("asset_deleted", {"id": asset_id})

            logger.info(f"Deleted asset: {asset_id}")
        return success

    def get_stats(self) -> dict:
        return {
            "total_assets": self.snippets.count(),
            "total_vectors": self.vectors.count,
            "by_type": self.snippets.count_by_type(),
        }
