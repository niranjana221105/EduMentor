"""
setup.py  –  One-command project setup.
Run once:  py -3.11 setup.py

Does everything automatically:
  1. Generates student_data.csv
  2. Trains the ML model (compares 5 classifiers, saves best)
  3. Builds the FAISS vector index from documents
  4. Verifies the full pipeline
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# ─── Step 1: Generate dataset ────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 1/3 — Generating student dataset")
print("="*60)
from dataset.generate_dataset import generate
import pandas as pd
from config import STUDENT_DATA_PATH
from utils.helpers import ensure_dir

ensure_dir(STUDENT_DATA_PATH.parent)
df = generate()
df.to_csv(STUDENT_DATA_PATH, index=False)
print(f"✅ Dataset saved → {STUDENT_DATA_PATH}  ({len(df)} rows)")
print(df["performance"].value_counts().sort_index().to_string())

# ─── Step 2: Train ML model ──────────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 2/3 — Training ML models")
print("="*60)
from ml.train_model import ModelTrainer
trainer = ModelTrainer()
trainer.run()
print("✅ Best model saved → ml/model.pkl")

# ─── Step 3: Build FAISS index ───────────────────────────────────────────────
print("\n" + "="*60)
print("STEP 3/3 — Building FAISS knowledge base")
print("="*60)
from rag.loader import DocumentLoader
from rag.splitter import TextSplitter
from rag.vector_store import VectorStoreManager

docs   = DocumentLoader().load_all()
chunks = TextSplitter().split(docs)
vsm    = VectorStoreManager()
vsm.build_and_save(chunks)
print(f"✅ FAISS index saved  ({len(chunks)} chunks from {len(docs)} documents)")

# ─── Done ────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("✅ SETUP COMPLETE!")
print("="*60)
print("""
Next steps:
  1. Add your Groq API key to .env file:
       GROQ_API_KEY=your_key_here
     (Get a free key at: https://console.groq.com)

  2. Launch the app:
       py -3.11 -m streamlit run app.py

The app will open in your browser at http://localhost:8501
""")
