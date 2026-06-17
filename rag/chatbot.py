"""
rag/chatbot.py  –  EduMentorChatbot — orchestrates the full RAG pipeline.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.loader import DocumentLoader
from rag.splitter import TextSplitter
from rag.vector_store import VectorStoreManager
from rag.retriever import SemanticRetriever
from rag.chain import build_qa_chain, build_study_plan_chain
from utils.helpers import get_logger

logger = get_logger(__name__)


class EduMentorChatbot:
    """
    High-level chatbot that exposes:
      ask(question)              → RAG-powered academic Q&A
      generate_study_plan(...)   → personalised study plan
    """

    def __init__(self, force_rebuild: bool = False) -> None:
        self._retriever = None
        self._load_vector_store(force_rebuild)
        # Chains built lazily on first use so runtime API key is always current
        self._qa_chain    = None
        self._plan_chain  = None

    # ── Public ────────────────────────────────────────────────────────────────

    def ask(self, question: str) -> str:
        """Answer a student question using RAG + Groq Llama 3.1."""
        if not question.strip():
            return "Please type a question."
        try:
            chain  = self._get_qa_chain()
            result = chain.invoke({"query": question})
            if isinstance(result, dict):
                return result.get("result", str(result))
            return str(result)
        except Exception as e:
            logger.error("QA error: %s", e)
            return f"⚠️ Error: {e}"

    def generate_study_plan(
        self,
        student_name: str,
        performance_category: str,
        confidence: float,
        attendance: float,
        study_hours: float,
        previous_marks: float,
        internal_marks: float,
        assignment_completion: float,
        sleep_hours: float,
        internet_usage: float,
    ) -> str:
        """Generate a personalised study plan for the student."""
        inputs = {
            "student_name":         student_name,
            "performance_category": performance_category,
            "confidence":           f"{confidence * 100:.1f}",
            "attendance":           attendance,
            "study_hours":          study_hours,
            "previous_marks":       previous_marks,
            "internal_marks":       internal_marks,
            "assignment_completion":assignment_completion,
            "sleep_hours":          sleep_hours,
            "internet_usage":       internet_usage,
            "question": (
                f"study plan {performance_category} student "
                "DBMS OS CN DSA ML Aptitude timetable exam preparation"
            ),
        }
        try:
            return self._get_plan_chain().invoke(inputs)
        except Exception as e:
            logger.error("Study plan error: %s", e)
            return f"⚠️ Error generating study plan: {e}"

    # ── Private ───────────────────────────────────────────────────────────────

    def _load_vector_store(self, force_rebuild: bool) -> None:
        """Load or build the FAISS index, then create the retriever."""
        vsm = VectorStoreManager()
        if force_rebuild or not vsm.exists():
            logger.info("Building FAISS knowledge base from documents…")
            docs   = DocumentLoader().load_all()
            chunks = TextSplitter().split(docs)
            vs     = vsm.build_and_save(chunks)
        else:
            logger.info("Loading existing FAISS index…")
            vs = vsm.load()
        self._retriever = SemanticRetriever(vs).get_retriever()
        logger.info("EduMentorChatbot: retriever ready.")

    def _get_qa_chain(self):
        """Build QA chain on first call (lazy — picks up current API key)."""
        if self._qa_chain is None:
            self._qa_chain = build_qa_chain(self._retriever)
        return self._qa_chain

    def _get_plan_chain(self):
        """Build study plan chain on first call (lazy)."""
        if self._plan_chain is None:
            self._plan_chain = build_study_plan_chain(self._retriever)
        return self._plan_chain
