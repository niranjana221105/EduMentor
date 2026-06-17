"""
config.py
---------
Central configuration for EduMentor AI.
All paths, model settings, and environment variables are managed here.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ─── Base Paths ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DOCUMENTS_DIR = BASE_DIR / "documents"
VECTORSTORE_DIR = BASE_DIR / "vectorstore" / "faiss_index"
MODEL_PATH = BASE_DIR / "ml" / "model.pkl"

# ─── Dataset ──────────────────────────────────────────────────────────────────
STUDENT_DATA_PATH = DATASET_DIR / "student_data.csv"

# ─── ML Configuration ─────────────────────────────────────────────────────────
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Performance label mapping (numeric → category)
PERFORMANCE_LABELS = {
    0: "Needs Improvement",
    1: "Average",
    2: "Good",
    3: "Excellent",
}

# Feature columns used for training
FEATURE_COLUMNS = [
    "attendance",
    "study_hours",
    "previous_marks",
    "internal_marks",
    "assignment_completion",
    "sleep_hours",
    "internet_usage",
]

TARGET_COLUMN = "performance"

# ─── RAG / Embeddings Configuration ───────────────────────────────────────────
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
RETRIEVER_K = 4  # Number of relevant chunks to retrieve

# ─── Groq LLM Configuration ───────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = "llama-3.1-8b-instant"   # Groq-hosted Llama 3.1
LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 1024

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
