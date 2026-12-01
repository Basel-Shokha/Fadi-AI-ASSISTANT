"""Shared core for the Fadi Haddad AI Assistant: persona, domain gate, text utils,
embeddings, retrieval and prompt construction. Used by ingest, training and local_runner."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_OUT_DIR = ROOT / "web" / "public" / "data"
