"""
rag/splitter.py  –  Split documents into overlapping chunks.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import List
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP
from utils.helpers import get_logger

logger = get_logger(__name__)


class TextSplitter:
    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
        )
        logger.info("TextSplitter ready (size=%d, overlap=%d)", chunk_size, chunk_overlap)

    def split(self, documents: List[Document]) -> List[Document]:
        if not documents:
            raise ValueError("No documents to split.")
        chunks = self._splitter.split_documents(documents)
        for i, c in enumerate(chunks):
            c.metadata["chunk_index"] = i
        logger.info("Split %d doc(s) → %d chunk(s)", len(documents), len(chunks))
        return chunks
