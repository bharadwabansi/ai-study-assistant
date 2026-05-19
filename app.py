import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from study_backend import (
    load_and_index_pdf,
    summarise_notes,
    generate_quiz,
    build_chat_chain,
    chat
)

load_dotenv()

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="🎓",
    layout="wide"          # ← full screen width
)

st.markdown("""
<style>
/* Full width content */
.block-container { padding: 2rem 3rem 2rem 3rem; max-width: 100% !important; }

/* Tab styling */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    padding: 8px 24px;
    border-radius: 8px;
    font-size: 15px;
    font-weight: 500;
}

/* Quiz option boxes */
.quiz-option {
    padding: 10px 16px;
    border-radius: 8px;
    margin: 5px 0;
    font-size: 14px;
    width: 100%;
}
.correct   { background: #e6f4ea; border: 1.5px solid #34a853; color: #1a7a35; }
.incorrect { background: #fce8e6; border: 1.5px solid #ea4335; color: #a50e0e; }
.neutral   { background: #f8f9fa; border: 1px solid #dadce0;   color: #333;    }

/* Source box */
.source-box {
    background: #f1f3f4;
    border-left: 3px solid #4CAF50;
    padding: 8px 14px;
    border-radius: 4px;
    font-size: 0.83em;
    color: #444;
    margin-top: 6px;
}

/* Score banner */
.score-banner {
    text-align: center;
    padding: 1.5rem;
    border-radius: 12px;
    font-size: 1.4rem;
    font-weight: 600;
    margin-bottom: 1.5rem;
}
.score-great  { background: #e6f4ea; color: #1a7a35; }
.score-ok     { background: #fef7e0; color: #8a5e00; }
.score-low    { background: #fce8e6; color: #a50e0e; }
</style>
""", unsafe_allow_html=True)

# ─── SESSION STATE ────────────────────────────────────────────────────────────

defaults = {
    "doc_name":       None,
    "full_text":      None,
    "vector_store":   None,
    "n_pages":        None,
    "summary":        None,
    "quiz":           [],
    "quiz_answers":   {},
    "quiz_submitted": False,
    "chat_chain":     None,
    "messages":       [],
    "active_tab":     0,       # 0=Summarise, 1=Quiz, 2=Chat
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("🎓 AI Study Assistant")
    st.caption("Upload your notes or any PDF to get started.")
    st.divider()

    uploaded = st.file_uploader("📂 Upload PDF notes", type=["pdf"])

    if uploaded and st.session_state.doc_name != uploaded.name:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        with st.spinner("🔍 Indexing your notes..."):
            vs, full_text, n_pages = load_and_index_pdf(tmp_path)
            os.unlink(tmp_path)

            st.session_state.doc_name       = uploaded.name
            st.session_state.full_text      = full_text
            st.session_state.vector_store   = vs
            st.session_state.n_pages        = n_pages
            st.session_state.summary        = None
            st.session_state.quiz           = []
            st.session_state.quiz_answers   = {}
            st.session_state.quiz_submitted = False
            st.session_state.chat_chain     = build_chat_chain(vs)
            st.session_state.messages       = []
            st.session_state.active_tab     = 0

        st.success("✅ Ready!")
        st.rerun()

    if st.session_state.doc_name:
        st.divider()
        st.markdown(f"**📄 {st.session_state.doc_name}**")
        st.metric("Pages", st.session_state.n_pages)
        if st.button("🗑️ Clear & upload new", use_container_width=True):
            for k, v in defaults.items():
                st.session_state[k] = v
            st.rerun()

    st.divider()
    st.caption("LangChain · FAISS · Groq · Streamlit")

# ─── MAIN ─────────────────────────────────────────────────────────────────────

st.title("🎓 AI Study Assistant")
st.caption("Summarise notes · Generate quizzes · Chat with memory")
st.divider()

if st.session_state.doc_name is None:
    # ── Landing screen ──
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("### 📝 Summarise\nGet a structured summary with key concepts, terms, and takeaways in one click.")
    with c2:
        st.markdown("### 🧠 Quiz\nAuto-generate MCQ questions to test your understanding. See correct answers instantly.")
    with c3:
        st.markdown("### 💬 Chat\nAsk follow-up questions. The assistant remembers the conversation context.")
    st.info("👈 Upload a PDF from the sidebar to get started.")
    st.stop()

# ── TABS ──────────────────────────────────────────────────────────────────────
# Streamlit doesn't support programmatic tab switching, so we use
# query_params as a workaround to stay on the correct tab after rerun.

tab1, tab2, tab3 = st.tabs(["📝 Summarise", "🧠 Quiz", "💬 Chat"])


# ══════════════════════════════════════════════════════════════════
# TAB 1 — SUMMARISE
# ══════════════════════════════════════════════════════════════════

with tab1:
    st.subheader("📝 Notes Summary")

    if st.session_state.summary is None:
        st.info("Click the button below to generate a structured summary of your notes.")
        if st.button("✨ Generate Summary", use_container_width=True, key="gen_summary"):
            with st.spinner("Reading your notes and summarising... (~15 sec)"):
                result = summarise_notes(st.session_state.full_text)
                st.session_state.summary = result
            st.rerun()
    else:
        col1, col2 = st.columns([5, 1])
        with col2:
            if st.button("🔄 Regenerate", key="regen_summary"):
                st.session_state.summary = None   # clear first
                st.rerun()                         # rerun → shows button again

        st.markdown(st.session_state.summary)
        st.divider()
        st.download_button(
            label="⬇️ Download Summary (.md)",
            data=st.session_state.summary,
            file_name="summary.md",
            mime="text/markdown",
            use_container_width=True
        )


# ══════════════════════════════════════════════════════════════════
# TAB 2 — QUIZ
# ══════════════════════════════════════════════════════════════════

with tab2:
    st.subheader("🧠 Quiz Generator")

    # ── Generate screen ──
    if not st.session_state.quiz:
        st.info("Generate MCQ questions from your notes. Choose how many you want.")
        num_q = st.slider("Number of questions", min_value=3, max_value=10, value=5, key="num_q")
        if st.button("🎯 Generate Quiz", use_container_width=True, key="gen_quiz"):
            with st.spinner(f"Creating {num_q} questions... (~15 sec)"):
                questions = generate_quiz(st.session_state.full_text, num_q)
            if questions:
                st.session_state.quiz           = questions
                st.session_state.quiz_answers   = {}
                st.session_state.quiz_submitted = False
                st.rerun()
            else:
                st.error("Quiz generation failed — try again.")

    # ── Attempt screen ──
    elif not st.session_state.quiz_submitted:
        questions = st.session_state.quiz
        st.info(f"Answer all {len(questions)} questions, then click Submit.")

        for i, q in enumerate(questions):
            st.markdown(f"**Q{i+1}. {q['question']}**")
            answer = st.radio(
                label="Choose one:",
                options=q["options"],
                index=None,
                label_visibility="collapsed",
                key=f"radio_{i}"
            )
            if answer:
                st.session_state.quiz_answers[i] = answer[0]
            st.write("")

        if st.button("✅ Submit Answers", use_container_width=True, key="submit_quiz"):
            if len(st.session_state.quiz_answers) < len(questions):
                st.warning("⚠️ Please answer all questions before submitting.")
            else:
                st.session_state.quiz_submitted = True
                st.rerun()

    # ── Results screen ──
    else:
        questions     = st.session_state.quiz
        correct_count = sum(
            1 for i, q in enumerate(questions)
            if st.session_state.quiz_answers.get(i) == q["answer"]
        )
        total = len(questions)
        pct   = int(correct_count / total * 100)

        # Score banner
        if pct == 100:
            css, emoji = "score-great", "🏆"
        elif pct >= 60:
            css, emoji = "score-ok", "👍"
        else:
            css, emoji = "score-low", "📖"

        st.markdown(
            f'<div class="score-banner {css}">{emoji} {correct_count}/{total} correct — {pct}%</div>',
            unsafe_allow_html=True
        )

        # Per-question results
        for i, q in enumerate(questions):
            user_ans    = st.session_state.quiz_answers.get(i, "")
            correct_ans = q["answer"]
            is_correct  = user_ans == correct_ans
            icon        = "✅" if is_correct else "❌"

            st.markdown(f"**{icon} Q{i+1}. {q['question']}**")
            for opt in q["options"]:
                letter = opt[0]
                if letter == correct_ans:
                    css_cls = "correct"
                elif letter == user_ans and not is_correct:
                    css_cls = "incorrect"
                else:
                    css_cls = "neutral"
                st.markdown(
                    f'<div class="quiz-option {css_cls}">{opt}</div>',
                    unsafe_allow_html=True
                )
            st.write("")

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Retake Same Quiz", use_container_width=True, key="retake"):
                st.session_state.quiz_answers   = {}
                st.session_state.quiz_submitted = False
                st.rerun()
        with col2:
            if st.button("🆕 Generate New Quiz", use_container_width=True, key="new_quiz"):
                st.session_state.quiz           = []
                st.session_state.quiz_answers   = {}
                st.session_state.quiz_submitted = False
                st.rerun()


# ══════════════════════════════════════════════════════════════════
# TAB 3 — CHAT WITH MEMORY
# ══════════════════════════════════════════════════════════════════

with tab3:
    st.subheader("💬 Chat with your Notes")
    st.caption("Ask anything. Follow-up questions work — the assistant remembers context.")

    # Chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📄 Sources"):
                    for page in msg["sources"]:
                        st.markdown(
                            f'<div class="source-box">Page {page}</div>',
                            unsafe_allow_html=True
                        )

    # Input
    if question := st.chat_input("Ask something about your notes..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = chat(st.session_state.chat_chain, question)
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander("📄 Sources"):
                    for page in result["sources"]:
                        st.markdown(
                            f'<div class="source-box">Page {page}</div>',
                            unsafe_allow_html=True
                        )

        st.session_state.messages.append({
            "role":    "assistant",
            "content": result["answer"],
            "sources": result["sources"]
        })