"""Search service - query -> embed -> FAISS+FLANN search -> return snippets.

Integrates: FAISS, FLANN, tree-sitter, pattern matching, event bus, profiler.
"""
from __future__ import annotations
import logging
import time
from localpieces.db.snippet_store import SnippetStore
from localpieces.db.vector_store import VectorStore
from localpieces.core.embeddings import EmbeddingEngine
from localpieces.config import SEARCH_TOP_K, SIMILARITY_THRESHOLD

logger = logging.getLogger(__name__)


class SearchService:
    """Semantic search over stored snippets using FAISS + FLANN."""

    def __init__(self, snippet_store: SnippetStore, vector_store: VectorStore,
                 embedding_engine: EmbeddingEngine):
        self.snippets = snippet_store
        self.vectors = vector_store
        self.embeddings = embedding_engine

        # Wired by main.py
        self.flann_index = None
        self.event_bus = None
        self.profiler = None
        self.tree_sitter = None

    def search(self, query: str, top_k: int = SEARCH_TOP_K,
               threshold: float = SIMILARITY_THRESHOLD,
               language: str | None = None) -> list[dict]:
        """Semantic search with FAISS + FLANN fusion, enriched results."""
        if not query.strip():
            return []

        t0 = time.perf_counter()

        query_embedding = self.embeddings.embed(query)

        # ── FAISS search ──
        faiss_results = self.vectors.search(query_embedding, top_k=top_k)

        # ── FLANN search (supplementary) ──
        flann_ids = set()
        if self.flann_index and self.flann_index.size > 0:
            try:
                flann_results = self.flann_index.search(query_embedding.tolist(), k=top_k)
                for fr in flann_results:
                    flann_ids.add(fr["id"])
            except Exception:
                pass

        # ── Merge results ──
        snippets = []
        seen_ids = set()
        for snippet_id, score in faiss_results:
            if score < threshold:
                continue
            if snippet_id in seen_ids:
                continue
            seen_ids.add(snippet_id)

            snippet = self.snippets.get(snippet_id)
            if snippet is None:
                continue
            if language and snippet["language"] != language:
                continue

            snippet["score"] = round(score, 4)
            snippet["faiss_match"] = True
            snippet["flann_match"] = snippet_id in flann_ids

            # Enrich with tree-sitter analysis
            if self.tree_sitter and self.tree_sitter.available:
                try:
                    defs = self.tree_sitter.extract_definitions(
                        snippet["content"], snippet["language"])
                    snippet["definition_count"] = len(defs)
                    if defs:
                        snippet["definition_names"] = [d["name"] for d in defs[:5]]
                except Exception:
                    pass

            snippets.append(snippet)

        # Add FLANN-only results that FAISS missed
        for fid in flann_ids:
            if fid in seen_ids:
                continue
            if len(snippets) >= top_k:
                break
            snippet = self.snippets.get(fid)
            if snippet is None:
                continue
            if language and snippet["language"] != language:
                continue
            seen_ids.add(fid)
            snippet["score"] = 0.5  # FLANN-only gets lower default score
            snippet["faiss_match"] = False
            snippet["flann_match"] = True
            snippets.append(snippet)

        elapsed_ms = (time.perf_counter() - t0) * 1000

        # ── Event emission ──
        if self.event_bus:
            self.event_bus.emit("search_performed", {
                "query": query[:100],
                "results": len(snippets),
                "top_score": snippets[0]["score"] if snippets else 0,
                "elapsed_ms": round(elapsed_ms, 1),
                "flann_supplemented": len(flann_ids) > 0,
            })

        # ── Profiling ──
        if self.profiler:
            self.profiler.record("search", elapsed_ms, {
                "query_len": len(query), "results": len(snippets),
            })

        return snippets
