"""
rag/retriever.py  –  Semantic retriever wrapping FAISS.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_community.vectorstores import FAISS
from langchain.schema import BaseRetriever
from config import RETRIEVER_K
from utils.helpers import get_logger

logger = get_logger(__name__)


class SemanticRetriever:
    def __init__(self, vector_store: FAISS, k: int = RETRIEVER_K) -> None:
        self._retriever: BaseRetriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": k}
        )
        logger.info("SemanticRetriever ready (top_k=%d).", k)

    def get_retriever(self) -> BaseRetriever:
        return self._retriever

    def retrieve(self, query: str) -> list:
        docs = self._retriever.invoke(query)
        logger.info("Retrieved %d chunk(s).", len(docs))
        return docs
