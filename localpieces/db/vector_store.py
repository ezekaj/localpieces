"""FAISS + SQLite hybrid vector store."""
from __future__ import annotations
import uuid
import logging
import numpy as np
import faiss
from pathlib import Path
from localpieces.config import FAISS_INDEX_PATH, EMBEDDING_DIM, SEARCH_TOP_K
from localpieces.db.engine import SQLiteEngine

logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS index backed by SQLite for metadata."""

    def __init__(self, engine: SQLiteEngine, index_path: Path = FAISS_INDEX_PATH,
                 dim: int = EMBEDDING_DIM):
        self.engine = engine
        self.index_path = index_path
        self.dim = dim
        self._id_map: list[str] = []
        self._load_or_create_index()

    def _load_or_create_index(self):
        if self.index_path.exists():
            try:
                loaded = faiss.read_index(str(self.index_path))
                if loaded.d != self.dim:
                    logger.warning(
                        f"FAISS index dim {loaded.d} != expected {self.dim}, rebuilding"
                    )
                    self._rebuild_index()
                    return
                self.index = loaded
                rows = self.engine.fetchall(
                    "SELECT snippet_id FROM vectors WHERE deleted=0 ORDER BY rowid"
                )
                self._id_map = [r["snippet_id"] for r in rows]
            except Exception as e:
                logger.error(f"Failed to load FAISS index: {e}, creating new")
                self.index = faiss.IndexFlatIP(self.dim)
                self._id_map = []
        else:
            self.index = faiss.IndexFlatIP(self.dim)
            self._id_map = []

    def add(self, snippet_id: str, embedding: np.ndarray) -> str:
        """Add a vector for a snippet. Returns vector id."""
        vec = embedding.astype(np.float32).reshape(1, -1)
        if vec.shape[1] != self.dim:
            raise ValueError(f"Embedding dim {vec.shape[1]} != index dim {self.dim}")
        faiss.normalize_L2(vec)

        self.index.add(vec)
        self._id_map.append(snippet_id)

        vec_id = str(uuid.uuid4())
        self.engine.execute(
            "INSERT INTO vectors (id, snippet_id, embedding) VALUES (?, ?, ?)",
            (vec_id, snippet_id, embedding.tobytes()),
        )
        self.engine.commit()
        return vec_id

    def search(self, query_embedding: np.ndarray, top_k: int = SEARCH_TOP_K) -> list[tuple]:
        """Search for similar vectors. Returns [(snippet_id, score), ...]."""
        if self.index.ntotal == 0:
            return []

        vec = query_embedding.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(vec)

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._id_map):
                continue
            clamped = max(0.0, min(1.0, float(score)))
            results.append((self._id_map[idx], clamped))
        return results

    def remove(self, snippet_id: str):
        """Soft-delete vectors for a snippet. Marks DB rows deleted, rebuilds FAISS."""
        self.engine.execute(
            "UPDATE vectors SET deleted=1 WHERE snippet_id=?", (snippet_id,)
        )
        self.engine.commit()
        self._rebuild_index()

    def purge_deleted(self):
        """Move deleted vectors to archive, then hard-delete."""
        self.engine.execute("""
            INSERT INTO archive_vectors (id, snippet_id, embedding, model, archived_at)
            SELECT id, snippet_id, embedding, model, datetime('now')
            FROM vectors WHERE deleted=1
        """)
        self.engine.execute("DELETE FROM vectors WHERE deleted=1")
        self.engine.commit()

    def _rebuild_index(self):
        """Rebuild FAISS index from non-deleted vectors."""
        rows = self.engine.fetchall(
            "SELECT snippet_id, embedding FROM vectors WHERE deleted=0 ORDER BY rowid"
        )
        self.index = faiss.IndexFlatIP(self.dim)
        self._id_map = []

        if rows:
            embeddings = []
            for row in rows:
                try:
                    vec = np.frombuffer(row["embedding"], dtype=np.float32)
                    if vec.shape[0] != self.dim:
                        logger.warning(
                            f"Skipping vector for {row['snippet_id']}: dim {vec.shape[0]} != {self.dim}"
                        )
                        continue
                    self._id_map.append(row["snippet_id"])
                    embeddings.append(vec.reshape(1, -1))
                except Exception as e:
                    logger.error(f"Corrupt vector for {row['snippet_id']}: {e}")
                    self.engine.execute(
                        "INSERT INTO corruption_log (table_name, record_id, error) VALUES (?, ?, ?)",
                        ("vectors", row["snippet_id"], str(e)),
                    )
            if embeddings:
                all_vecs = np.vstack(embeddings)
                faiss.normalize_L2(all_vecs)
                self.index.add(all_vecs)
            self.engine.commit()

    def save(self):
        """Persist FAISS index to disk."""
        faiss.write_index(self.index, str(self.index_path))

    def get_all_vectors(self) -> dict[str, list[float]]:
        """Return all vectors as {snippet_id: vector_list} for FLANN indexing."""
        rows = self.engine.fetchall(
            "SELECT snippet_id, embedding FROM vectors WHERE deleted=0"
        )
        result = {}
        for row in rows:
            try:
                vec = np.frombuffer(row["embedding"], dtype=np.float32)
                if vec.shape[0] == self.dim:
                    result[row["snippet_id"]] = vec.tolist()
            except Exception:
                pass
        return result

    @property
    def count(self) -> int:
        return self.index.ntotal
