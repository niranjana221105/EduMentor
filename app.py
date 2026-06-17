"""
app.py  –  EduMentor AI  |  Streamlit Application
Run:  py -3.11 -m streamlit run app.py
"""
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

# ── Page config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="EduMentor AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 1.5rem;}
.stTabs [data-baseweb="tab-list"] {gap: 12px;}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 8px 20px;
    font-weight: 600;
}
.metric-card {
    background: #f8fafc;
    border-left: 4px solid #667eea;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin: 0.3rem 0;
}
div[data-testid="stChatMessage"] {border-radius: 12px; margin: 4px 0;}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS — cached loaders (load once, reuse across reruns)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_predictor():
    """Load ML model — cached so it never reloads on rerun."""
    from ml.predict import PerformancePredictor
    return PerformancePredictor()


@st.cache_resource(show_spinner=False)
def load_chatbot():
    """Build/load FAISS + LangChain chains — cached after first load."""
    from rag.chatbot import EduMentorChatbot
    return EduMentorChatbot()


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE DEFAULTS
# ══════════════════════════════════════════════════════════════════════════════
def _init_state():
    defaults = {
        "prediction":    None,
        "profile":       {},
        "chat_history":  [],
        "study_plan":    None,
        "pending_q":     None,
        "groq_key_input": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center; padding: .5rem 0 0.2rem">
  <span style="font-size:2.8rem; font-weight:800; color:#1E3A5F">🎓 EduMentor AI</span><br>
  <span style="font-size:1.05rem; color:#666">
    AI-Powered Student Performance Predictor &amp; Personalized Learning Assistant
  </span>
</div>
""", unsafe_allow_html=True)
st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# API KEY CHECK — show banner if key missing
# ══════════════════════════════════════════════════════════════════════════════
from config import GROQ_API_KEY as _cfg_key

# Allow runtime override through the UI
_runtime_key = st.session_state.get("groq_key_runtime", "")
ACTIVE_KEY = _runtime_key or _cfg_key

if not ACTIVE_KEY:
    st.warning("""
⚠️ **Groq API Key not found.**

The AI Assistant and Study Plan features need a free Groq API key.
Get one at 👉 https://console.groq.com  (free, takes 30 seconds)

Enter your key below to use those features right now, OR add it to a `.env` file and restart:
```
GROQ_API_KEY=your_key_here
```
""")
    key_col, btn_col = st.columns([4, 1])
    with key_col:
        typed_key = st.text_input(
            "Groq API Key", type="password",
            placeholder="gsk_...",
            label_visibility="collapsed",
        )
    with btn_col:
        if st.button("Apply Key", type="primary", use_container_width=True):
            if typed_key.strip():
                st.session_state["groq_key_runtime"] = typed_key.strip()
                os.environ["GROQ_API_KEY"] = typed_key.strip()
                # Bust the chatbot cache so it rebuilds with the new key
                load_chatbot.clear()
                st.rerun()
            else:
                st.error("Please enter a valid key.")
    st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# LOAD BACKEND SERVICES
# ══════════════════════════════════════════════════════════════════════════════
# ML Predictor
predictor_ok  = False
predictor_err = ""
try:
    predictor = load_predictor()
    predictor_ok = True
except Exception as e:
    predictor_err = str(e)

# Chatbot (only attempt if key is available)
chatbot_ok  = False
chatbot_err = ""
chatbot     = None
if ACTIVE_KEY:
    # Inject key so config picks it up even without a .env file
    os.environ["GROQ_API_KEY"] = ACTIVE_KEY
    try:
        with st.spinner("⚙️ Loading knowledge base… (first run ~30s, then instant)"):
            chatbot = load_chatbot()
        chatbot_ok = True
    except Exception as e:
        chatbot_err = str(e)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — student profile
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📋 Student Profile")

    name = st.text_input("Your Name", value="", placeholder="e.g. Arjun Kumar")

    st.markdown("### 📚 Academic Details")
    attendance            = st.slider("Attendance (%)",              0,   100, 75)
    study_hours           = st.slider("Study Hours / Day (hrs)",     0.0, 12.0, 3.0, 0.5)
    previous_marks        = st.slider("Previous Marks  (/100)",      0,   100, 65)
    internal_marks        = st.slider("Internal Marks  (/50)",       0,   50,  30)
    assignment_completion = st.slider("Assignments Done (%)",        0,   100, 70)

    st.markdown("### 🌙 Lifestyle")
    sleep_hours    = st.slider("Sleep Hours / Day (hrs)",            0.0, 12.0, 7.0, 0.5)
    internet_usage = st.slider("Internet Usage (hrs / Day)",         0.0, 12.0, 3.0, 0.5)

    st.divider()

    predict_btn = st.button(
        "🔍 Predict My Performance",
        use_container_width=True,
        type="primary",
        disabled=not predictor_ok,
    )

    if not predictor_ok:
        st.error(f"ML model unavailable:\n{predictor_err}\n\nRun: `py -3.11 ml/train_model.py`")

    st.divider()
    st.caption("EduMentor AI · v1.0")


# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs([
    "📊 Performance Prediction",
    "💬 AI Learning Assistant",
    "📅 Personalized Study Plan",
])


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TAB 1 — PERFORMANCE PREDICTION                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝
with tab1:
    st.subheader("🎯 Student Performance Prediction")

    # ── Handle predict button ────────────────────────────────────────────────
    if predict_btn and predictor_ok:
        from utils.helpers import validate_student_input
        data = {
            "attendance":            float(attendance),
            "study_hours":           float(study_hours),
            "previous_marks":        float(previous_marks),
            "internal_marks":        float(internal_marks),
            "assignment_completion": float(assignment_completion),
            "sleep_hours":           float(sleep_hours),
            "internet_usage":        float(internet_usage),
        }
        valid, err = validate_student_input(data)
        if not valid:
            st.error(f"❌ Invalid input: {err}")
        else:
            with st.spinner("🔮 Analysing your academic profile…"):
                result = predictor.predict(data)
            st.session_state.prediction = result
            st.session_state.profile    = {"name": name.strip() or "Student", **data}
            # Clear stale study plan when profile changes
            st.session_state.study_plan = None

    # ── Show result ──────────────────────────────────────────────────────────
    if st.session_state.prediction:
        r = st.session_state.prediction
        p = st.session_state.profile

        COLOR = {
            "Excellent":        "#2ecc71",
            "Good":             "#3498db",
            "Average":          "#f39c12",
            "Needs Improvement":"#e74c3c",
        }
        EMOJI = {
            "Excellent":"🏆", "Good":"👍",
            "Average":"📚",  "Needs Improvement":"💪",
        }
        c = COLOR.get(r.category, "#667eea")
        e = EMOJI.get(r.category, "🎓")

        # Result banner
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,{c}cc,{c});
                    border-radius:16px;padding:2rem 1.5rem;
                    color:#fff;text-align:center;margin:1rem 0;
                    box-shadow:0 4px 15px {c}55">
          <div style="font-size:3.5rem;line-height:1.1">{e}</div>
          <h2 style="margin:.5rem 0 .2rem;font-size:2rem">{r.category}</h2>
          <p style="font-size:1.15rem;margin:.2rem 0;opacity:.95">
            Confidence: <strong>{r.confidence*100:.1f}%</strong>
          </p>
          <p style="font-size:.85rem;margin:.5rem 0 0;opacity:.75">
            Algorithm: {r.model_name}
          </p>
        </div>
        """, unsafe_allow_html=True)

        # Metrics grid
        st.markdown("#### 📋 Your Profile Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🏫 Attendance",       f"{p['attendance']:.0f}%")
        c2.metric("📖 Study hrs/day",    f"{p['study_hours']:.1f} hrs")
        c3.metric("📝 Previous Marks",   f"{p['previous_marks']:.0f}/100")
        c4.metric("📋 Internal Marks",   f"{p['internal_marks']:.0f}/50")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("✅ Assignments",      f"{p['assignment_completion']:.0f}%")
        c6.metric("😴 Sleep hrs/day",    f"{p['sleep_hours']:.1f} hrs")
        c7.metric("🌐 Internet/day",     f"{p['internet_usage']:.1f} hrs")
        c8.metric("🎯 Confidence",       f"{r.confidence*100:.1f}%")

        st.info("💡 Switch to **AI Learning Assistant** or **Personalized Study Plan** tab for guidance!")

    else:
        # Placeholder when no prediction yet
        st.info("👈 Fill in your profile on the left sidebar and click **Predict My Performance**.")

        st.markdown("#### 🏷️ Performance Categories")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("""
            <div style="background:#2ecc7122;border-left:4px solid #2ecc71;
                        border-radius:8px;padding:.8rem;text-align:center">
              <div style="font-size:1.8rem">🏆</div>
              <strong>Excellent</strong><br>
              <small>Score ≥ 70 | Outstanding performance</small>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div style="background:#3498db22;border-left:4px solid #3498db;
                        border-radius:8px;padding:.8rem;text-align:center">
              <div style="font-size:1.8rem">👍</div>
              <strong>Good</strong><br>
              <small>Score 55–70 | Above average</small>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown("""
            <div style="background:#f39c1222;border-left:4px solid #f39c12;
                        border-radius:8px;padding:.8rem;text-align:center">
              <div style="font-size:1.8rem">📚</div>
              <strong>Average</strong><br>
              <small>Score 40–55 | Meeting basics</small>
            </div>""", unsafe_allow_html=True)
        with col4:
            st.markdown("""
            <div style="background:#e74c3c22;border-left:4px solid #e74c3c;
                        border-radius:8px;padding:.8rem;text-align:center">
              <div style="font-size:1.8rem">💪</div>
              <strong>Needs Improvement</strong><br>
              <small>Score &lt; 40 | Focus required</small>
            </div>""", unsafe_allow_html=True)

        st.markdown("#### 🤖 About the ML Model")
        st.markdown("""
        The prediction engine trains and compares **5 scikit-learn classifiers** on 600 student records:

        | Algorithm | Role |
        |-----------|------|
        | Logistic Regression | Linear boundary classifier |
        | Decision Tree | Rule-based tree classifier |
        | Random Forest | Ensemble of 100 trees |
        | SVM (RBF kernel) | Maximum-margin classifier |
        | KNN (k=5) | Nearest-neighbour classifier |

        The model with the **highest test accuracy is auto-selected** and saved to `ml/model.pkl`.
        """)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TAB 2 — AI LEARNING ASSISTANT                                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝
with tab2:
    st.subheader("💬 AI Learning Assistant")
    st.caption("Answers are grounded in your DBMS, OS, CN, DSA, ML & Aptitude study notes via RAG.")

    if not ACTIVE_KEY:
        st.warning("🔑 Add your **Groq API Key** at the top of this page to use the AI assistant.")
    elif not chatbot_ok:
        st.error(f"❌ AI backend failed to load:\n\n```\n{chatbot_err}\n```")
    else:
        # Quick suggestion buttons
        st.markdown("**💡 Try a quick question:**")
        suggestions = [
            "Explain DBMS normalization",
            "What is deadlock in OS?",
            "Difference between TCP and UDP",
            "Explain Big O notation",
            "What is supervised learning?",
            "Aptitude tips for campus placement",
            "Explain Binary Search Tree",
            "What is virtual memory?",
            "Explain SQL joins with examples",
        ]
        row1 = st.columns(3)
        row2 = st.columns(3)
        row3 = st.columns(3)
        rows = row1 + row2 + row3
        for i, suggestion in enumerate(suggestions):
            if rows[i].button(suggestion, key=f"sug_{i}", use_container_width=True):
                st.session_state.pending_q = suggestion

        st.divider()

        # Chat history display
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat input
        user_input = st.chat_input("Ask anything about DBMS, OS, CN, DSA, ML, Aptitude…")

        # Merge pending (button click) with typed input
        if st.session_state.pending_q:
            user_input = st.session_state.pending_q
            st.session_state.pending_q = None

        if user_input:
            # Display user message
            with st.chat_message("user"):
                st.markdown(user_input)
            st.session_state.chat_history.append({"role": "user", "content": user_input})

            # Get and display AI response
            with st.chat_message("assistant"):
                with st.spinner("🔍 Searching knowledge base…"):
                    response = chatbot.ask(user_input)
                st.markdown(response)
            st.session_state.chat_history.append({"role": "assistant", "content": response})

        # Clear chat button
        if st.session_state.chat_history:
            st.divider()
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TAB 3 — PERSONALIZED STUDY PLAN                                       ║
# ╚══════════════════════════════════════════════════════════════════════════╝
with tab3:
    st.subheader("📅 Personalized Study Plan Generator")
    st.caption("AI generates a complete weekly timetable, exam strategy & motivation based on your profile.")

    if not ACTIVE_KEY:
        st.warning("🔑 Add your **Groq API Key** at the top of this page to generate a study plan.")
    elif not chatbot_ok:
        st.error(f"❌ AI backend failed:\n\n```\n{chatbot_err}\n```")
    elif st.session_state.prediction is None:
        st.info("👈 Go to **Tab 1**, fill in your profile, and click **Predict My Performance** first.")
    else:
        r = st.session_state.prediction
        p = st.session_state.profile

        # Profile summary card
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#667eeacc,#764ba2cc);
                    border-radius:12px;padding:1.2rem 1.5rem;color:#fff;margin-bottom:1rem">
          <h4 style="margin:0 0 .5rem">👤 {p.get('name','Student')} — Ready for your plan!</h4>
          <span style="font-size:.9rem;opacity:.9">
            Predicted: <strong>{r.category}</strong> &nbsp;|&nbsp;
            Confidence: <strong>{r.confidence*100:.1f}%</strong> &nbsp;|&nbsp;
            Study hrs: <strong>{p.get('study_hours',0):.1f}/day</strong> &nbsp;|&nbsp;
            Attendance: <strong>{p.get('attendance',0):.0f}%</strong>
          </span>
        </div>
        """, unsafe_allow_html=True)

        generate_btn = st.button(
            "🚀 Generate My Personalized Study Plan",
            type="primary",
            use_container_width=True,
        )

        if generate_btn:
            with st.spinner("📝 AI is crafting your personalised plan… (may take 10–20s)"):
                plan = chatbot.generate_study_plan(
                    student_name         = p.get("name", "Student"),
                    performance_category = r.category,
                    confidence           = r.confidence,
                    attendance           = p.get("attendance", 0),
                    study_hours          = p.get("study_hours", 0),
                    previous_marks       = p.get("previous_marks", 0),
                    internal_marks       = p.get("internal_marks", 0),
                    assignment_completion= p.get("assignment_completion", 0),
                    sleep_hours          = p.get("sleep_hours", 0),
                    internet_usage       = p.get("internet_usage", 0),
                )
            st.session_state.study_plan = plan

        if st.session_state.study_plan:
            st.divider()
            st.markdown(st.session_state.study_plan)
            st.divider()
            st.download_button(
                label="📥 Download Study Plan as .txt",
                data=st.session_state.study_plan,
                file_name=f"StudyPlan_{p.get('name','Student').replace(' ','_')}.txt",
                mime="text/plain",
                use_container_width=True,
            )


# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<p style='text-align:center;color:#aaa;font-size:.8rem;padding-bottom:.5rem'>
  EduMentor AI &nbsp;·&nbsp; LangChain &nbsp;·&nbsp; Groq Llama 3.1 &nbsp;·&nbsp;
  FAISS &nbsp;·&nbsp; HuggingFace Embeddings &nbsp;·&nbsp; scikit-learn &nbsp;·&nbsp; Streamlit
</p>
""", unsafe_allow_html=True)
