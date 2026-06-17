# 🎓 EduMentor AI
**AI-Powered Student Performance Predictor & Personalized Learning Assistant**

> LangChain · Groq Llama 3.1 · FAISS · HuggingFace Embeddings · scikit-learn · Streamlit

---

## 📌 What It Does

1. **Predicts** academic performance (Excellent / Good / Average / Needs Improvement) using a trained ML model.
2. **Answers** academic questions (DBMS, OS, CN, DSA, ML, Aptitude) via RAG — FAISS + Groq Llama 3.1.
3. **Generates** a fully personalised study plan: daily schedule, weekly timetable, exam strategy, motivation.

---

## 🏗️ Architecture

```
Student Input
     │
     ▼
Preprocessing (StandardScaler)
     │
     ▼
ML Model (best of 5 sklearn classifiers) → Category + Confidence
     │
     ▼
RAG Pipeline
Documents → Splitter → HuggingFace Embeddings → FAISS → Retriever
     │
     ▼
LangChain + Groq Llama 3.1
     │
     ▼
Personalised Answer / Study Plan
```

---

## 📁 Project Structure

```
EduMentor-AI/
├── app.py                  ← Streamlit UI (entry point)
├── config.py               ← All settings & paths
├── requirements.txt
├── .env.example
├── README.md
│
├── dataset/
│   ├── generate_dataset.py ← Synthetic data generator
│   └── student_data.csv    ← 600 student records
│
├── documents/              ← Knowledge base (study notes)
│   ├── DBMS.txt
│   ├── DSA.txt
│   ├── OS.txt
│   ├── CN.txt
│   ├── ML.txt
│   └── Aptitude.txt
│
├── ml/
│   ├── preprocessing.py    ← Clean, impute, scale data
│   ├── train_model.py      ← Train 5 models, save best
│   └── predict.py          ← Load model & run inference
│
├── rag/
│   ├── loader.py           ← Load PDF/TXT documents
│   ├── splitter.py         ← Chunk documents
│   ├── embeddings.py       ← HuggingFace embedding singleton
│   ├── vector_store.py     ← FAISS build/load/save
│   ├── retriever.py        ← Semantic retriever
│   ├── chain.py            ← QA + Study Plan LangChain chains
│   └── chatbot.py          ← High-level chatbot class
│
├── utils/
│   ├── helpers.py          ← Logger, validators, formatters
│   └── prompts.py          ← All PromptTemplates
│
└── vectorstore/
    └── faiss_index/        ← Auto-generated FAISS index
```

---

## ⚙️ Installation & Setup

```bash
# 1. Install dependencies (Python 3.11 recommended)
py -3.11 -m pip install -r requirements.txt

# 2. Set your Groq API key (free at https://console.groq.com)
copy .env.example .env
# Edit .env → GROQ_API_KEY=your_key_here

# 3. Generate dataset
py -3.11 dataset/generate_dataset.py

# 4. Train ML model
py -3.11 ml/train_model.py

# 5. Launch the app
py -3.11 -m streamlit run app.py
```

---

## 🎮 Usage

| Tab | What you get |
|-----|-------------|
| 📊 Prediction | Fill sidebar → click Predict → see category + confidence |
| 💬 AI Assistant | Ask anything about DBMS/OS/CN/DSA/ML/Aptitude |
| 📅 Study Plan | One click generates full personalised plan (downloadable) |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11 |
| UI | Streamlit |
| ML | scikit-learn (LR, DT, RF, SVM, KNN) |
| LLM | Groq — Llama 3.1 8B Instant |
| Orchestration | LangChain 0.2 |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector DB | FAISS (CPU) |
| Data | Pandas, NumPy |
| Persistence | Joblib |

---

## 🔮 Future Enhancements

- Upload custom PDFs through the UI
- Subject-wise score breakdown
- Google Calendar integration for study scheduling
- Multi-language support
- Student login + performance history
- Deploy to Streamlit Cloud / AWS

---
*Built with ❤️ using LangChain, Groq, FAISS, and scikit-learn*
