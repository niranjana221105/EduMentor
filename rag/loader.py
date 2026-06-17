"""
rag/loader.py  –  Load .pdf and .txt documents from /documents.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import List
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader

from config import DOCUMENTS_DIR
from utils.helpers import get_logger

logger = get_logger(__name__)


class DocumentLoader:
    SUPPORTED = (".pdf", ".txt")

    def __init__(self, documents_dir: Path = DOCUMENTS_DIR) -> None:
        self.documents_dir = documents_dir

    def load_all(self) -> List[Document]:
        if not self.documents_dir.exists():
            raise FileNotFoundError(f"Documents dir not found: {self.documents_dir}")
        files = [f for f in sorted(self.documents_dir.iterdir())
                 if f.suffix.lower() in self.SUPPORTED]
        if not files:
            raise ValueError(f"No .pdf/.txt files in {self.documents_dir}")
        docs: List[Document] = []
        for f in files:
            loaded = self._load_file(f)
            docs.extend(loaded)
            logger.info("  Loaded %-20s → %d doc(s)", f.name, len(loaded))
        logger.info("Total docs loaded: %d", len(docs))
        return docs

    def _load_file(self, path: Path) -> List[Document]:
        try:
            if path.suffix.lower() == ".pdf":
                return PyPDFLoader(str(path)).load()
            return TextLoader(str(path), encoding="utf-8").load()
        except Exception as e:
            logger.warning("Failed to load %s: %s", path.name, e)
            return []
