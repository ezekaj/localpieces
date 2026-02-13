"""WPE (Weighted Positional Encoding) embedding utilities.

Mirrors libembedding_utils from Pieces OS - segment, deduplicate, cosine matrix.
"""
from __future__ import annotations
import logging
import numpy as np

logger = logging.getLogger(__name__)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix for a set of vectors.

    Args:
        vectors: (n, dim) array of embeddings

    Returns:
        (n, n) similarity matrix
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-10, None)
    normalized = vectors / norms
    return normalized @ normalized.T


def wpe_segment(text: str, embed_fn, max_chunk: int = 256,
                overlap: int = 64) -> list[dict]:
    """Segment text with weighted positional encoding.

    Splits text into chunks and weights embeddings by position
    (center chunks get higher weight than edge chunks).

    Args:
        text: Input text
        embed_fn: Function that takes str and returns np.ndarray
        max_chunk: Maximum words per chunk
        overlap: Word overlap between chunks

    Returns:
        List of {text, embedding, weight, position}
    """
    words = text.split()
    if len(words) <= max_chunk:
        emb = embed_fn(text)
        return [{"text": text, "embedding": emb, "weight": 1.0, "position": 0}]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_chunk, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append({"text": chunk_text, "start": start, "end": end})
        start += max_chunk - overlap

    # Compute weights: Gaussian centered on middle
    n = len(chunks)
    center = (n - 1) / 2.0
    sigma = max(n / 3.0, 1.0)
    weights = [np.exp(-0.5 * ((i - center) / sigma) ** 2) for i in range(n)]
    total = sum(weights)
    weights = [w / total for w in weights]

    results = []
    for i, chunk in enumerate(chunks):
        emb = embed_fn(chunk["text"])
        results.append({
            "text": chunk["text"],
            "embedding": emb,
            "weight": round(weights[i], 4),
            "position": i,
        })
    return results


def wpe_combine(segments: list[dict]) -> np.ndarray:
    """Combine WPE segments into a single weighted embedding."""
    if not segments:
        return np.zeros(0)
    embeddings = np.array([s["embedding"] for s in segments])
    weights = np.array([s["weight"] for s in segments])[:, np.newaxis]
    combined = np.sum(embeddings * weights, axis=0)
    norm = np.linalg.norm(combined)
    if norm > 1e-10:
        combined = combined / norm
    return combined.astype(np.float32)


def wpe_deduplicate(embeddings: np.ndarray, threshold: float = 0.95) -> list[int]:
    """Find duplicate embeddings using cosine similarity.

    Args:
        embeddings: (n, dim) array
        threshold: Similarity threshold for deduplication

    Returns:
        List of indices to keep (unique embeddings)
    """
    if len(embeddings) == 0:
        return []

    sim_matrix = cosine_similarity_matrix(embeddings)
    n = len(embeddings)
    keep = []
    removed = set()

    for i in range(n):
        if i in removed:
            continue
        keep.append(i)
        for j in range(i + 1, n):
            if j not in removed and sim_matrix[i, j] > threshold:
                removed.add(j)

    return keep


def find_nearest(query: np.ndarray, embeddings: np.ndarray, top_k: int = 5) -> list[dict]:
    """Find nearest embeddings to a query vector.

    Returns:
        List of {index, similarity} sorted by similarity descending
    """
    if len(embeddings) == 0:
        return []
    norms_q = np.linalg.norm(query)
    norms_e = np.linalg.norm(embeddings, axis=1)
    if norms_q < 1e-10:
        return []
    similarities = embeddings @ query / (norms_e * norms_q + 1e-10)
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [{"index": int(i), "similarity": float(similarities[i])} for i in top_indices]


def embedding_stats(embeddings: np.ndarray) -> dict:
    """Compute statistics about a set of embeddings."""
    if len(embeddings) == 0:
        return {"count": 0}
    norms = np.linalg.norm(embeddings, axis=1)
    sim_matrix = cosine_similarity_matrix(embeddings)
    # Get upper triangle (excluding diagonal)
    n = len(embeddings)
    upper = sim_matrix[np.triu_indices(n, k=1)]
    return {
        "count": n,
        "dim": embeddings.shape[1],
        "mean_norm": float(norms.mean()),
        "std_norm": float(norms.std()),
        "mean_pairwise_sim": float(upper.mean()) if len(upper) > 0 else 0.0,
        "max_pairwise_sim": float(upper.max()) if len(upper) > 0 else 0.0,
        "min_pairwise_sim": float(upper.min()) if len(upper) > 0 else 0.0,
    }
