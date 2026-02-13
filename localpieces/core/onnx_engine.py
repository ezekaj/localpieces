"""ONNX inference engine for running custom ML models locally."""
from __future__ import annotations
import logging
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except ImportError:
    ORT_AVAILABLE = False


class ONNXEngine:
    """Load and run ONNX models with session management."""

    def __init__(self, cache_dir: str | Path | None = None):
        self.available = ORT_AVAILABLE
        self._sessions: dict[str, ort.InferenceSession] = {}
        self._model_info: dict[str, dict] = {}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def load_model(self, name: str, model_path: str | Path,
                   providers: list[str] | None = None) -> bool:
        """Load an ONNX model into a session."""
        if not self.available:
            logger.error("onnxruntime not installed")
            return False
        try:
            path = Path(model_path)
            if not path.exists():
                logger.error(f"Model not found: {path}")
                return False

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = 4

            providers = providers or ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)

            # Collect model info
            inputs = {inp.name: {"shape": inp.shape, "type": inp.type} for inp in session.get_inputs()}
            outputs = {out.name: {"shape": out.shape, "type": out.type} for out in session.get_outputs()}

            self._sessions[name] = session
            self._model_info[name] = {
                "path": str(path),
                "inputs": inputs,
                "outputs": outputs,
                "providers": session.get_providers(),
                "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            logger.info(f"ONNX model '{name}' loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load ONNX model '{name}': {e}")
            return False

    def unload_model(self, name: str) -> bool:
        """Unload a model session."""
        if name in self._sessions:
            del self._sessions[name]
            del self._model_info[name]
            return True
        return False

    def run(self, name: str, inputs: dict[str, np.ndarray]) -> list[np.ndarray] | None:
        """Run inference on a loaded model."""
        session = self._sessions.get(name)
        if not session:
            logger.error(f"Model '{name}' not loaded")
            return None
        try:
            start = time.time()
            results = session.run(None, inputs)
            elapsed = time.time() - start
            logger.debug(f"ONNX inference '{name}': {elapsed:.3f}s")
            return results
        except Exception as e:
            logger.error(f"ONNX inference failed for '{name}': {e}")
            return None

    def run_embedding(self, name: str, texts: list[str],
                      tokenizer=None) -> np.ndarray | None:
        """Run an embedding model (expects tokenizer for preprocessing)."""
        if not tokenizer:
            logger.error("Tokenizer required for embedding inference")
            return None
        session = self._sessions.get(name)
        if not session:
            return None
        try:
            encoded = tokenizer.encode_batch(texts)
            max_len = max(len(e.ids) for e in encoded)
            batch_size = len(texts)

            input_ids = np.zeros((batch_size, max_len), dtype=np.int64)
            attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)

            for i, enc in enumerate(encoded):
                length = len(enc.ids)
                input_ids[i, :length] = enc.ids
                attention_mask[i, :length] = enc.attention_mask

            feed = {"input_ids": input_ids, "attention_mask": attention_mask}
            # Add token_type_ids if model expects it
            input_names = {inp.name for inp in session.get_inputs()}
            if "token_type_ids" in input_names:
                feed["token_type_ids"] = np.zeros_like(input_ids)

            outputs = session.run(None, feed)
            # Mean pooling
            token_embeddings = outputs[0]
            mask = attention_mask[:, :, np.newaxis].astype(np.float32)
            pooled = np.sum(token_embeddings * mask, axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            return (pooled / np.clip(norms, 1e-10, None)).astype(np.float32)
        except Exception as e:
            logger.error(f"Embedding inference failed: {e}")
            return None

    def get_model_info(self, name: str) -> dict | None:
        """Get info about a loaded model."""
        return self._model_info.get(name)

    def list_models(self) -> list[dict]:
        """List all loaded models."""
        return [{"name": name, **info} for name, info in self._model_info.items()]

    def get_status(self) -> dict:
        return {
            "available": self.available,
            "loaded_models": len(self._sessions),
            "models": list(self._model_info.keys()),
            "providers": ort.get_available_providers() if self.available else [],
        }
