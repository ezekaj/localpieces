"""Embedding engine using LM Studio's OpenAI-compatible API.

Calls LM Studio's /v1/embeddings endpoint for all embedding operations.
Fallback chain: LM Studio → Jina AI Cloud → ONNX Runtime.
"""
from __future__ import annotations
import logging
import json
import os
import urllib.request
import urllib.error
import numpy as np
from localpieces.config import EMBEDDING_DIM

logger = logging.getLogger(__name__)

LMSTUDIO_URL = "http://127.0.0.1:1234"
LMSTUDIO_EMBED_URL = f"{LMSTUDIO_URL}/v1/embeddings"
JINA_API_URL = "https://api.jina.ai/v1/embeddings"
JINA_MODEL = "jina-embeddings-v3"


class EmbeddingEngine:
    """LM Studio embedding engine with Jina AI cloud and ONNX fallback.

    Fallback chain: LM Studio → Jina AI → ONNX
    """

    def __init__(self):
        self.dim = EMBEDDING_DIM
        self._mode = None  # "lmstudio", "jina", or "onnx"
        self._onnx_session = None
        self._onnx_tokenizer = None
        self._lmstudio_model = None
        self._jina_api_key = os.environ.get("JINA_API_KEY", "")

    def _load(self):
        if self._mode is not None:
            return

        # Try LM Studio first
        if self._try_lmstudio():
            self._mode = "lmstudio"
            logger.info(f"Using LM Studio embeddings (model: {self._lmstudio_model})")
            return

        # Try Jina AI cloud
        if self._jina_api_key and self._try_jina():
            self._mode = "jina"
            logger.info(f"Using Jina AI cloud embeddings (model: {JINA_MODEL})")
            return

        # Fall back to ONNX
        logger.info("LM Studio and Jina not available, falling back to ONNX...")
        self._load_onnx()
        self._mode = "onnx"

    def _try_lmstudio(self) -> bool:
        """Check if LM Studio is running and has an embedding model loaded."""
        try:
            req = urllib.request.Request(f"{LMSTUDIO_URL}/v1/models")
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read())
                models = data.get("data", [])
                # Prefer dedicated embedding models
                embed_model = None
                for m in models:
                    mid = m["id"].lower()
                    if "embed" in mid or "e5" in mid or "bge" in mid:
                        embed_model = m["id"]
                        break
                # Fall back to first model if no dedicated embedding model
                if not embed_model and models:
                    embed_model = models[0]["id"]
                if embed_model:
                    self._lmstudio_model = embed_model
                    test = self._lmstudio_embed_raw(["test"])
                    if test is not None:
                        self.dim = len(test[0])
                        return True
        except Exception as e:
            logger.debug(f"LM Studio not available: {e}")
        return False

    def _lmstudio_embed_raw(self, texts: list[str]) -> list[list[float]] | None:
        """Call LM Studio /v1/embeddings endpoint."""
        try:
            payload = json.dumps({
                "input": texts,
                "model": self._lmstudio_model,
            }).encode()

            req = urllib.request.Request(
                LMSTUDIO_EMBED_URL,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
                # Sort by index to maintain order
                embeddings = sorted(data["data"], key=lambda x: x["index"])
                return [e["embedding"] for e in embeddings]
        except Exception as e:
            logger.error(f"LM Studio embedding call failed: {e}")
            return None

    def _try_jina(self) -> bool:
        """Check if Jina AI API is available."""
        try:
            result = self._jina_embed_raw(["test"])
            if result is not None:
                self.dim = len(result[0])
                return True
        except Exception as e:
            logger.debug(f"Jina AI not available: {e}")
        return False

    def _jina_embed_raw(self, texts: list[str]) -> list[list[float]] | None:
        """Call Jina AI /v1/embeddings endpoint."""
        try:
            payload = json.dumps({
                "input": texts,
                "model": JINA_MODEL,
            }).encode()
            req = urllib.request.Request(
                JINA_API_URL,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._jina_api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
                embeddings = sorted(data["data"], key=lambda x: x["index"])
                return [e["embedding"] for e in embeddings]
        except Exception as e:
            logger.error(f"Jina AI embedding call failed: {e}")
            return None

    def _load_onnx(self):
        """Load ONNX model as fallback."""
        import tokenizers
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        repo_id = "sentence-transformers/all-MiniLM-L6-v2"
        logger.info("Loading ONNX embedding model...")
        self._onnx_tokenizer = tokenizers.Tokenizer.from_pretrained(repo_id)
        self._onnx_tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self._onnx_tokenizer.enable_truncation(max_length=256)

        model_path = hf_hub_download(repo_id=repo_id, filename="onnx/model.onnx")
        self._onnx_session = ort.InferenceSession(model_path)
        self.dim = 384
        logger.info("ONNX embedding model ready")

    def _onnx_mean_pool(self, token_embeddings: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        mask = attention_mask[:, :, np.newaxis].astype(np.float32)
        summed = np.sum(token_embeddings * mask, axis=1)
        counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-10, a_max=None)
        return (pooled / norms).astype(np.float32)

    def _onnx_embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        encoded_batch = self._onnx_tokenizer.encode_batch(texts)
        max_len = max(len(e.ids) for e in encoded_batch)
        batch_size = len(texts)

        input_ids = np.zeros((batch_size, max_len), dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)

        for i, encoded in enumerate(encoded_batch):
            length = len(encoded.ids)
            input_ids[i, :length] = encoded.ids
            attention_mask[i, :length] = encoded.attention_mask

        token_type_ids = np.zeros_like(input_ids)
        outputs = self._onnx_session.run(None, {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        })
        return self._onnx_mean_pool(outputs[0], attention_mask)

    def _api_embed(self, texts: list[str]) -> list[list[float]] | None:
        """Try current API backend (LM Studio or Jina)."""
        if self._mode == "lmstudio":
            return self._lmstudio_embed_raw(texts)
        elif self._mode == "jina":
            return self._jina_embed_raw(texts)
        return None

    def embed(self, text: str) -> np.ndarray:
        """Embed a single text string. Returns (dim,) float32 array."""
        self._load()

        if self._mode in ("lmstudio", "jina"):
            result = self._api_embed([text])
            if result:
                vec = np.array(result[0], dtype=np.float32)
                vec = vec / (np.linalg.norm(vec) + 1e-10)
                return vec
            # Fallback to ONNX on failure
            if self._onnx_session is None:
                self._load_onnx()
            return self._onnx_embed([text])[0]

        return self._onnx_embed([text])[0]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts. Returns (n, dim) float32 array."""
        self._load()

        if self._mode in ("lmstudio", "jina"):
            result = self._api_embed(texts)
            if result:
                vecs = np.array(result, dtype=np.float32)
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                norms = np.clip(norms, a_min=1e-10, a_max=None)
                return vecs / norms
            if self._onnx_session is None:
                self._load_onnx()
            return self._onnx_embed(texts)

        return self._onnx_embed(texts)

    @property
    def loaded(self) -> bool:
        return self._mode is not None

    @property
    def backend(self) -> str:
        return self._mode or "not loaded"
