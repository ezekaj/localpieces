"""Clipboard service - clipboard -> full intelligence pipeline -> store.

Integrates: code detection, tree-sitter, patterns, embeddings, dedup, events, profiling.
"""
from __future__ import annotations
import hashlib
import logging
import time
from localpieces.db.snippet_store import SnippetStore
from localpieces.db.vector_store import VectorStore
from localpieces.core.embeddings import EmbeddingEngine
from localpieces.core.code_intel import CodeIntelligence
from localpieces.core.wpe import segment_and_embed
from localpieces.db.engine import SQLiteEngine
from localpieces.config import DEDUP_THRESHOLD

logger = logging.getLogger(__name__)


class ClipboardService:
    """Processes clipboard captures through the full intelligence pipeline."""

    def __init__(self, engine: SQLiteEngine, snippet_store: SnippetStore,
                 vector_store: VectorStore, embedding_engine: EmbeddingEngine):
        self.engine = engine
        self.snippets = snippet_store
        self.vectors = vector_store
        self.embeddings = embedding_engine
        self.code_intel = CodeIntelligence()
        self.capture_count = 0

        # Wired by main.py
        self.event_bus = None
        self.profiler = None
        self.tree_sitter = None
        self.pattern_matcher = None
        self.flann_index = None

    async def process_clip(self, content: str, source_app: str = "") -> dict:
        """Process clipboard capture through the full pipeline.

        Pipeline:
        1. Language detection
        2. Embedding generation
        3. Deduplication check (FAISS cosine similarity)
        4. Tree-sitter AST analysis
        5. Pattern detection (security scan)
        6. Store snippet + vector
        7. Update FLANN index
        8. Emit events + profile timing
        """
        content = content.strip()
        if not content:
            return None

        try:
            t0 = time.perf_counter()

            # ── 1. Language detection ──
            language = self.code_intel.detect_language(content)

            # ── 2. Embedding (WPE pipeline for long content) ──
            embedding = segment_and_embed(
                content, self.embeddings,
                tree_sitter=self.tree_sitter, language=language,
            )

            # ── 3. Deduplication ──
            similar = self.vectors.search(embedding, top_k=3)
            for sid, score in similar:
                if score >= DEDUP_THRESHOLD:
                    logger.debug(f"Duplicate detected (score={score:.3f}), skipping")
                    if self.event_bus:
                        self.event_bus.emit("clipboard_duplicate", {
                            "score": round(score, 3),
                            "similar_id": sid,
                            "source_app": source_app,
                        })
                    return None

            # ── 4. Tree-sitter analysis ──
            definitions = []
            imports = []
            if self.tree_sitter and self.tree_sitter.available:
                try:
                    definitions = self.tree_sitter.extract_definitions(content, language)
                    imports = self.tree_sitter.extract_imports(content, language)
                except Exception:
                    pass

            # ── 5. Pattern detection ──
            security_issues = []
            if self.pattern_matcher:
                try:
                    matches = self.pattern_matcher.detect(content, categories=["security"])
                    security_issues = [m for m in matches if m.get("severity") in ("high", "medium")]
                except Exception:
                    pass

            # ── Complexity ──
            complexity = self.code_intel.analyze_complexity(content, language)

            # Generate title from first line
            first_line = content.split("\n")[0][:80].strip()
            title = first_line if first_line else "Clipboard capture"

            # ── Store snippet ──
            snippet = self.snippets.create(
                content=content,
                title=title,
                language=language,
                source="clipboard",
                source_app=source_app,
                complexity_score=complexity.get("complexity_score", 0),
            )

            # ── 6. Store vector ──
            try:
                self.vectors.add(snippet["id"], embedding)
            except Exception as e:
                logger.error(f"Failed to store vector for {snippet['id']}: {e}")

            # ── Store in clipboard_history ──
            content_hash = hashlib.md5(content.encode()).hexdigest()
            self.engine.execute(
                "INSERT INTO clipboard_history (id, content, content_hash, source_app, snippet_id) VALUES (?, ?, ?, ?, ?)",
                (snippet["id"], content, content_hash, source_app, snippet["id"]),
            )
            self.engine.commit()

            # ── 7. Update FLANN ──
            if self.flann_index and self.flann_index.available:
                try:
                    self.flann_index.add_vector(snippet["id"], embedding.tolist())
                except Exception:
                    pass

            elapsed_ms = (time.perf_counter() - t0) * 1000
            self.capture_count += 1

            # ── 8. Events + profiling ──
            if self.event_bus:
                self.event_bus.emit("clipboard_capture", {
                    "id": snippet["id"],
                    "language": language,
                    "source_app": source_app,
                    "char_count": len(content),
                    "definitions": len(definitions),
                    "imports": len(imports),
                    "security_issues": len(security_issues),
                    "complexity_score": complexity.get("complexity_score", 0),
                    "elapsed_ms": round(elapsed_ms, 1),
                    "capture_number": self.capture_count,
                })

            if self.profiler:
                self.profiler.record("clipboard_capture", elapsed_ms, {
                    "language": language, "source_app": source_app,
                    "content_len": len(content),
                })

            # Warn about security issues from clipboard
            if security_issues:
                logger.warning(
                    f"Clipboard capture has {len(security_issues)} security issues "
                    f"({', '.join(s['label'] for s in security_issues[:3])})"
                )

            logger.info(
                f"Captured clipboard #{self.capture_count}: {language} "
                f"({len(content)} chars, {len(definitions)} defs, "
                f"{len(security_issues)} sec issues, {elapsed_ms:.0f}ms)"
            )
            return snippet

        except Exception as e:
            logger.error(f"Failed to process clipboard: {e}")
            return None

    def get_history(self, limit: int = 50) -> list[dict]:
        """Get recent clipboard history."""
        rows = self.engine.fetchall(
            "SELECT * FROM clipboard_history ORDER BY captured_at DESC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in rows]
