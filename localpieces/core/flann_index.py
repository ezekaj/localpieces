"""FLANN approximate nearest neighbor indexing.

Mirrors runtime_vector_search.dylib - FLANN-based ANN with multiple
index types (KDTree, KMeans, Hierarchical Clustering).
"""
from __future__ import annotations
import logging
import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
    FLANN_AVAILABLE = True
except ImportError:
    FLANN_AVAILABLE = False


class FLANNIndex:
    """FLANN-based approximate nearest neighbor search.

    Supports KDTree, KMeans, and Composite index types.
    Faster than brute-force for large datasets (>10K vectors).
    """

    INDEX_TYPES = {
        "kdtree": 1,       # FLANN_INDEX_KDTREE
        "kmeans": 2,       # FLANN_INDEX_KMEANS
        "composite": 3,    # FLANN_INDEX_COMPOSITE
        "linear": 0,       # FLANN_INDEX_LINEAR (brute force)
        "autotuned": 255,  # FLANN_INDEX_AUTOTUNED
    }

    def __init__(self, index_type: str = "kdtree", trees: int = 5):
        self.available = FLANN_AVAILABLE
        self._index_type = index_type
        self._trees = trees
        self._flann = None
        self._data: np.ndarray | None = None
        self._ids: list[str] = []
        self._dim: int = 0

    def build(self, vectors: dict[str, list[float]], index_type: str | None = None):
        """Build FLANN index from {id: vector} dict."""
        if not self.available or not vectors:
            return False

        itype = index_type or self._index_type
        self._ids = list(vectors.keys())
        self._data = np.array([vectors[k] for k in self._ids], dtype=np.float32)
        self._dim = self._data.shape[1]

        # Configure index parameters
        if itype == "kdtree":
            index_params = dict(algorithm=self.INDEX_TYPES["kdtree"], trees=self._trees)
        elif itype == "kmeans":
            index_params = dict(algorithm=self.INDEX_TYPES["kmeans"],
                                branching=32, iterations=11, centers_init=0)
        elif itype == "composite":
            index_params = dict(algorithm=self.INDEX_TYPES["composite"],
                                trees=self._trees, branching=32, iterations=11)
        elif itype == "autotuned":
            index_params = dict(algorithm=self.INDEX_TYPES["autotuned"],
                                target_precision=0.9, build_weight=0.01,
                                memory_weight=0, sample_fraction=0.1)
        else:
            index_params = dict(algorithm=self.INDEX_TYPES["linear"])

        search_params = dict(checks=50)

        try:
            self._flann = cv2.FlannBasedMatcher(index_params, search_params)
            # FlannBasedMatcher needs descriptors added
            self._flann.add([self._data])
            self._flann.train()
            logger.info(f"FLANN index built: {itype}, {len(self._ids)} vectors, dim={self._dim}")
            return True
        except Exception as e:
            logger.error(f"FLANN build failed: {e}")
            self._flann = None
            return False

    def search(self, query: list[float], k: int = 10) -> list[dict]:
        """Search for k nearest neighbors."""
        if not self._flann or self._data is None:
            return []
        try:
            q = np.array([query], dtype=np.float32)
            matches = self._flann.knnMatch(q, k=min(k, len(self._ids)))
            results = []
            for match_list in matches:
                for m in match_list:
                    idx = m.trainIdx
                    if 0 <= idx < len(self._ids):
                        results.append({
                            "id": self._ids[idx],
                            "distance": float(m.distance),
                            "score": 1.0 / (1.0 + float(m.distance)),
                        })
            results.sort(key=lambda x: x["distance"])
            return results[:k]
        except Exception as e:
            logger.error(f"FLANN search failed: {e}")
            return []

    def search_batch(self, queries: list[list[float]], k: int = 10) -> list[list[dict]]:
        """Search for k nearest neighbors for multiple queries."""
        return [self.search(q, k=k) for q in queries]

    def add_vector(self, vec_id: str, vector: list[float]):
        """Add a single vector (requires rebuild)."""
        if self._data is not None:
            self._ids.append(vec_id)
            new_vec = np.array([vector], dtype=np.float32)
            self._data = np.vstack([self._data, new_vec])
        else:
            self._ids = [vec_id]
            self._data = np.array([vector], dtype=np.float32)
            self._dim = len(vector)
        # Rebuild needed for FLANN
        self._rebuild()

    def remove_vector(self, vec_id: str):
        """Remove a vector by ID (requires rebuild)."""
        if vec_id not in self._ids:
            return
        idx = self._ids.index(vec_id)
        self._ids.pop(idx)
        self._data = np.delete(self._data, idx, axis=0)
        if len(self._ids) > 0:
            self._rebuild()
        else:
            self._flann = None

    def _rebuild(self):
        """Rebuild the FLANN index from current data."""
        if self._data is not None and len(self._ids) > 0:
            vectors = {self._ids[i]: self._data[i].tolist() for i in range(len(self._ids))}
            self.build(vectors, self._index_type)

    @property
    def size(self) -> int:
        return len(self._ids)

    def get_status(self) -> dict:
        return {
            "available": self.available,
            "index_type": self._index_type,
            "trees": self._trees,
            "vector_count": len(self._ids),
            "dimension": self._dim,
            "built": self._flann is not None,
        }
