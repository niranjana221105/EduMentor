"""
rag/chain.py  –  LangChain QA + Study Plan chains using Groq Llama 3.1.
Key is read from os.environ at call-time so runtime UI overrides work.
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain.schema import BaseRetriever
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.schema.runnable import RunnableLambda
from langchain.schema.output_parser import StrOutputParser

from config import GROQ_MODEL_NAME, LLM_TEMPERATURE, LLM_MAX_TOKENS
from utils.prompts import RAG_QA_PROMPT, STUDY_PLAN_PROMPT
from utils.helpers import get_logger

logger = get_logger(__name__)


def _llm() -> ChatGroq:
    """Read API key at call-time so UI-supplied keys work."""
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Either add it to the .env file or enter it in the app UI."
        )
    return ChatGroq(
        api_key=key,
        model_name=GROQ_MODEL_NAME,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
    )


def build_qa_chain(retriever: BaseRetriever) -> RetrievalQA:
    """General RAG Q&A chain: question → FAISS → Groq Llama 3.1 → answer."""
    chain = RetrievalQA.from_chain_type(
        llm=_llm(),
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
        chain_type_kwargs={"prompt": RAG_QA_PROMPT},
    )
    logger.info("QA chain built (%s).", GROQ_MODEL_NAME)
    return chain


def build_study_plan_chain(retriever: BaseRetriever):
    """Personalised study plan chain using LCEL."""

    def _retrieve_and_inject(inputs: dict) -> dict:
        query = inputs.get(
            "question",
            "study plan exam preparation timetable DBMS OS CN DSA ML Aptitude",
        )
        docs = retriever.invoke(query)
        context = "\n\n".join(d.page_content for d in docs)
        return {**inputs, "context": context}

    chain = (
        RunnableLambda(_retrieve_and_inject)
        | STUDY_PLAN_PROMPT
        | _llm()
        | StrOutputParser()
    )
    logger.info("Study plan chain built (%s).", GROQ_MODEL_NAME)
    return chain
