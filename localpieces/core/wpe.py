"""WPE - Windowed Positional Encoding for content segmentation.

Mirrors Pieces OS libembedding_utils' wpe_segment / wpe_deduplicate / wpe_encode pipeline.
Long content is split at natural boundaries, each segment embedded separately,
then combined via length-weighted average for a single high-quality vector.
"""
from __future__ import annotations
import logging
import re
import numpy as np

logger = logging.getLogger(__name__)

# Segment size targets (in characters, roughly ~4 chars/token)
MAX_SEGMENT_CHARS = 1024  # ~256 tokens
MIN_SEGMENT_CHARS = 64    # Don't create tiny segments
OVERLAP_CHARS = 64        # Overlap between segments for context continuity

# Code boundary patterns (used when tree-sitter not available)
CODE_BOUNDARY_RE = re.compile(
    r"(?:^|\n)"
    r"(?:"
    r"(?:def |class |function |func |fn |pub fn |async def |export )"  # function/class defs
    r"|(?:import |from .+ import |require\(|#include )"                # imports
    r"|(?:// ?={3,}|# ?={3,}|/\* ?={3,})"                             # section dividers
    r")",
    re.MULTILINE,
)


def segment(text: str, max_chars: int = MAX_SEGMENT_CHARS,
            tree_sitter=None, language: str = "") -> list[dict]:
    """Split content into meaningful segments.

    Returns list of {"text": str, "start": int, "end": int, "type": str}.
    """
    if len(text) <= max_chars:
        return [{"text": text, "start": 0, "end": len(text), "type": "full"}]

    # Try tree-sitter based splitting first (most accurate)
    if tree_sitter and tree_sitter.available and language:
        segments = _segment_by_ast(text, tree_sitter, language, max_chars)
        if segments:
            return segments

    # Fall back to code-boundary splitting
    segments = _segment_by_boundaries(text, max_chars)
    if segments:
        return segments

    # Last resort: sliding window
    return _segment_sliding_window(text, max_chars)


def _segment_by_ast(text: str, tree_sitter, language: str,
                    max_chars: int) -> list[dict]:
    """Split at function/class boundaries using tree-sitter."""
    try:
        defs = tree_sitter.extract_definitions(text, language)
        if not defs:
            return []

        lines = text.split("\n")
        segments = []
        last_end = 0

        for d in defs:
            start_line = d.get("start_line", 0)
            end_line = d.get("end_line", start_line)

            # Convert line numbers to char offsets
            start_char = sum(len(lines[i]) + 1 for i in range(min(start_line, len(lines))))
            end_char = sum(len(lines[i]) + 1 for i in range(min(end_line + 1, len(lines))))

            # Capture any gap before this definition
            if start_char > last_end and start_char - last_end >= MIN_SEGMENT_CHARS:
                gap_text = text[last_end:start_char].strip()
                if gap_text:
                    segments.append({
                        "text": gap_text,
                        "start": last_end,
                        "end": start_char,
                        "type": "context",
                    })

            # The definition itself
            def_text = text[start_char:end_char].strip()
            if def_text:
                # If definition is too long, sub-segment it
                if len(def_text) > max_chars:
                    for sub in _segment_sliding_window(def_text, max_chars):
                        sub["start"] += start_char
                        sub["end"] += start_char
                        sub["type"] = d.get("type", "definition")
                        segments.append(sub)
                else:
                    segments.append({
                        "text": def_text,
                        "start": start_char,
                        "end": end_char,
                        "type": d.get("type", "definition"),
                    })

            last_end = end_char

        # Capture trailing content
        if last_end < len(text):
            tail = text[last_end:].strip()
            if tail and len(tail) >= MIN_SEGMENT_CHARS:
                segments.append({
                    "text": tail,
                    "start": last_end,
                    "end": len(text),
                    "type": "context",
                })

        return segments if len(segments) > 1 else []
    except Exception as e:
        logger.debug(f"AST segmentation failed: {e}")
        return []


def _segment_by_boundaries(text: str, max_chars: int) -> list[dict]:
    """Split at code boundaries (def, class, import blocks)."""
    matches = list(CODE_BOUNDARY_RE.finditer(text))
    if len(matches) < 2:
        return []

    segments = []
    positions = [m.start() for m in matches] + [len(text)]

    for i in range(len(positions) - 1):
        start = positions[i]
        end = positions[i + 1]
        chunk = text[start:end].strip()

        if not chunk or len(chunk) < MIN_SEGMENT_CHARS:
            continue

        if len(chunk) > max_chars:
            for sub in _segment_sliding_window(chunk, max_chars):
                sub["start"] += start
                sub["end"] += start
                segments.append(sub)
        else:
            segments.append({
                "text": chunk,
                "start": start,
                "end": end,
                "type": "block",
            })

    return segments if len(segments) > 1 else []


def _segment_sliding_window(text: str, max_chars: int) -> list[dict]:
    """Sliding window with overlap as last resort."""
    segments = []
    pos = 0
    step = max_chars - OVERLAP_CHARS

    while pos < len(text):
        end = min(pos + max_chars, len(text))
        # Try to break at a newline
        if end < len(text):
            nl = text.rfind("\n", pos + step // 2, end)
            if nl > pos:
                end = nl + 1

        chunk = text[pos:end].strip()
        if chunk and len(chunk) >= MIN_SEGMENT_CHARS:
            segments.append({
                "text": chunk,
                "start": pos,
                "end": end,
                "type": "window",
            })

        pos += step
        if pos >= len(text):
            break

    return segments


def deduplicate(segments: list[dict], embeddings: np.ndarray,
                threshold: float = 0.92) -> tuple[list[dict], np.ndarray]:
    """Remove near-duplicate segments using cosine similarity.

    Returns filtered (segments, embeddings).
    """
    if len(segments) <= 1:
        return segments, embeddings

    # Normalize for cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-10, None)
    normed = embeddings / norms

    keep = [0]  # Always keep first segment
    for i in range(1, len(segments)):
        # Check similarity against all kept segments
        is_dup = False
        for j in keep:
            sim = float(np.dot(normed[i], normed[j]))
            if sim >= threshold:
                is_dup = True
                break
        if not is_dup:
            keep.append(i)

    if len(keep) == len(segments):
        return segments, embeddings

    logger.debug(f"WPE dedup: {len(segments)} → {len(keep)} segments")
    return [segments[i] for i in keep], embeddings[keep]


def encode(segments: list[dict], embeddings: np.ndarray) -> np.ndarray:
    """Combine segment embeddings via length-weighted average.

    Longer segments contribute more to the final vector.
    Returns a single (dim,) vector.
    """
    if len(segments) == 0:
        return embeddings[0] if len(embeddings) > 0 else np.zeros(0)

    if len(segments) == 1:
        return embeddings[0]

    # Weight by segment text length
    weights = np.array([len(s["text"]) for s in segments], dtype=np.float32)
    weights = weights / weights.sum()

    combined = np.average(embeddings, axis=0, weights=weights).astype(np.float32)
    # Normalize
    norm = np.linalg.norm(combined)
    if norm > 1e-10:
        combined = combined / norm

    return combined


def segment_and_embed(text: str, embedding_engine, tree_sitter=None,
                      language: str = "") -> np.ndarray:
    """Full WPE pipeline: segment → embed → deduplicate → encode.

    For short texts (< MAX_SEGMENT_CHARS), just embeds directly.
    For long texts, segments and produces a weighted combined vector.
    """
    if len(text) <= MAX_SEGMENT_CHARS:
        return embedding_engine.embed(text)

    # 1. Segment
    segments = segment(text, tree_sitter=tree_sitter, language=language)
    if len(segments) <= 1:
        return embedding_engine.embed(text[:MAX_SEGMENT_CHARS * 2])

    # 2. Batch embed all segments
    texts = [s["text"] for s in segments]
    embeddings = embedding_engine.embed_batch(texts)

    # 3. Deduplicate
    segments, embeddings = deduplicate(segments, embeddings)

    # 4. Combine
    return encode(segments, embeddings)
