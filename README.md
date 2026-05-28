# 🎓 AI Study Assistant

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python) ![LangChain](https://img.shields.io/badge/LangChain-RAG-yellow) ![Groq](https://img.shields.io/badge/Groq-Llama3-black) ![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-purple) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?logo=streamlit)

> Upload your PDF notes → get an instant **structured summary**, an **auto-generated MCQ quiz**, and a **conversational tutor** that remembers the whole session.

🚀 **Live Demo:** [ai-study-assistant-anumzn3qkbjabxgpu8cn86.streamlit.app](https://ai-study-assistant-anumzn3qkbjabxgpu8cn86.streamlit.app/)

---

## 🧩 Problem Statement

Students spend more time re-reading notes than actually testing their understanding. Passive reading doesn't reveal gaps in knowledge, and generic AI chatbots forget what was discussed two messages ago. This app turns any set of PDF notes into an **active study session**: it extracts key concepts, generates targeted quiz questions, and holds a context-aware conversation — all grounded in *your* material.

---

## 🏗️ Architecture

```
┌───────────────────────────────────────────────────────────┐
│                    Streamlit Frontend (app.py)             │
│                                                           │
│   [Upload PDF]   [Summarise]   [Quiz Me]   [Chat]         │
└──────┬──────────────┬──────────────┬────────────┬─────────┘
       │              │              │            │
       ▼              ▼              ▼            ▼
┌─────────────┐  ┌─────────┐  ┌──────────┐  ┌────────────┐
│study_backend│  │ Summary │  │  Quiz    │  │  Chat with │
│    .py      │  │ Module  │  │ Generator│  │  Memory    │
│(RAG Core)   │  └────┬────┘  └────┬─────┘  └─────┬──────┘
└──────┬──────┘       │            │               │
       │              └────────────┴───────────────┘
       │                           │
┌──────▼──────────────────────────▼──────────────────────┐
│                  LangChain Pipeline                      │
│                                                         │
│  PyPDFLoader → Text Splitter → HuggingFace Embeddings  │
│                                    ↓                    │
│                             FAISS Vector Store          │
│                                    ↓                    │
│              Retriever → ConversationBufferMemory       │
│                                    ↓                    │
│                        Groq API (Llama 3)               │
└─────────────────────────────────────────────────────────┘
```

---

## ✨ Features

### 📝 Smart Summary
Generates a structured breakdown of your notes with:
- Key concepts and definitions
- Core takeaways per section
- Important terms highlighted

### 🧠 Auto Quiz
- Generates multiple-choice questions (MCQs) from your content
- 4 options per question with a correct answer
- Live score tracking as you answer

### 💬 Conversational Q&A with Memory
- Ask follow-up questions naturally
- The assistant remembers previous turns in the session
- Answers stay grounded in your uploaded material

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| RAG + Chains | LangChain |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (local) |
| Vector Store | FAISS |
| LLM | Groq API — Llama 3 |
| Memory | LangChain `ConversationBufferMemory` |
| PDF Parsing | LangChain PyPDFLoader |

---

## 📁 Project Structure

```
ai-study-assistant/
├── app.py               # Streamlit UI — tabs for Summary, Quiz, Chat
├── study_backend.py     # RAG pipeline, summary, quiz, and QA chain logic
├── requirements.txt
├── .gitignore
└── sample_docs/         # Example PDFs to try
```

---

## 🚀 Setup & Run Locally

### Prerequisites

- Python 3.10+
- A free [Groq API key](https://console.groq.com/)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/bharadwabansi/ai-study-assistant.git
cd ai-study-assistant

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your Groq API key
export GROQ_API_KEY=your_key_here
# On Windows: set GROQ_API_KEY=your_key_here

# 4. Launch the app
streamlit run app.py
```

### Usage

1. Open `http://localhost:8501`
2. Upload your PDF notes in the sidebar
3. Choose a tab:
   - **Summary** → click "Generate Summary"
   - **Quiz** → click "Generate Quiz" and answer the MCQs
   - **Chat** → type questions and get answers with memory

---

## 📸 App Preview

Upload PDF
<img width="1892" height="853" alt="image" src="https://github.com/user-attachments/assets/c02edef2-110d-4e08-988f-4d7c3b50d7df" />

Summary Tab
<img width="1899" height="858" alt="image" src="https://github.com/user-attachments/assets/4537426c-5d28-4ebf-b8d3-129d0f9c21fb" />

Quiz Tab
<img width="1912" height="839" alt="Screenshot 2026-05-28 175237" src="https://github.com/user-attachments/assets/8a44c46a-f3ea-49c9-8395-1deb81eeb0a7" />

<img width="1898" height="848" alt="image" src="https://github.com/user-attachments/assets/9b186e8e-c9f0-4394-9c75-26c4139787a6" />


Chat Tab
<img width="1919" height="820" alt="image" src="https://github.com/user-attachments/assets/077a27c0-3697-4de9-8cbd-4ce45edafc98" />


---

## 🔐 Privacy

HuggingFace embeddings run **fully locally**. Only retrieved text chunks are sent to Groq — your full PDF stays on your machine.

---
