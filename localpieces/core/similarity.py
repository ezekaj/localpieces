"""Similarity engine - dot product scoring and deduplication."""
import numpy as np
from localpieces.config import DEDUP_THRESHOLD


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    b_norm = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(a_norm, b_norm))


def is_duplicate(embedding: np.ndarray, existing_embeddings: list[np.ndarray],
                 threshold: float = DEDUP_THRESHOLD) -> bool:
    """Check if an embedding is a near-duplicate of any existing one."""
    for existing in existing_embeddings:
        if cosine_similarity(embedding, existing) >= threshold:
            return True
    return False


def rank_results(query_embedding: np.ndarray, candidate_embeddings: list[np.ndarray],
                 candidate_ids: list[str]) -> list[tuple[str, float]]:
    """Rank candidates by similarity to query."""
    q_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
    results = []
    for emb, cid in zip(candidate_embeddings, candidate_ids):
        c_norm = emb / (np.linalg.norm(emb) + 1e-10)
        score = float(np.dot(q_norm, c_norm))
        results.append((cid, score))
    results.sort(key=lambda x: x[1], reverse=True)
    return results
