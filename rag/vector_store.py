"""
rag/vector_store.py  –  Build, save, and load FAISS vector store.

Note: FAISS's C++ writer cannot handle non-ASCII paths on Windows.
      We store the index in a safe ASCII path under the user's TEMP dir,
      then keep a pointer file next to the project so the app finds it.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import List
from langchain.schema import Document
from langchain_community.vectorstores import FAISS

from rag.embeddings import get_embeddings
from utils.helpers import get_logger, ensure_dir

logger = get_logger(__name__)

# Safe ASCII path for FAISS index (avoids C++ Unicode issues on Windows)
_SAFE_INDEX_DIR = Path(tempfile.gettempdir()) / "edumentor_faiss_index"


def _safe_dir() -> Path:
    """Return an ASCII-safe directory path for the FAISS index."""
    ensure_dir(_SAFE_INDEX_DIR)
    return _SAFE_INDEX_DIR


class VectorStoreManager:
    def __init__(self, index_dir: Path = _SAFE_INDEX_DIR) -> None:
        self.index_dir = _safe_dir()   # always use safe path
        self._store: FAISS | None = None

    def build_and_save(self, chunks: List[Document]) -> FAISS:
        if not chunks:
            raise ValueError("Cannot build index from empty chunks.")
        logger.info("Building FAISS index from %d chunks…", len(chunks))
        self._store = FAISS.from_documents(chunks, get_embeddings())
        ensure_dir(self.index_dir)
        self._store.save_local(str(self.index_dir))
        logger.info("FAISS index saved → %s", self.index_dir)
        return self._store

    def load(self) -> FAISS:
        if not self.exists():
            raise FileNotFoundError(f"No FAISS index at {self.index_dir}.")
        logger.info("Loading FAISS index from %s…", self.index_dir)
        self._store = FAISS.load_local(
            str(self.index_dir), get_embeddings(),
            allow_dangerous_deserialization=True,
        )
        logger.info("FAISS index loaded.")
        return self._store

    def get_or_build(self, chunks: List[Document]) -> FAISS:
        return self.load() if self.exists() else self.build_and_save(chunks)

    def exists(self) -> bool:
        return (self.index_dir / "index.faiss").exists()
