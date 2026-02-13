"""Configuration for LocalPieces."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "localpieces.db"
FAISS_INDEX_PATH = DATA_DIR / "faiss.index"
STATIC_DIR = BASE_DIR / "localpieces" / "static"

# Server
HOST = "127.0.0.1"
PORT = 10000

# Embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Clipboard monitor
CLIPBOARD_POLL_INTERVAL = 1.0  # seconds
MIN_CLIP_LENGTH = 5

# Vector search
SEARCH_TOP_K = 20
SIMILARITY_THRESHOLD = 0.3
DEDUP_THRESHOLD = 0.95

# Ensure data directory exists
DATA_DIR.mkdir(parents=True, exist_ok=True)
