import json
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

load_dotenv()

# ─── SHARED: Embeddings + LLM (loaded once, reused across all 3 features) ────

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

def get_llm():
    # st.secrets works on Streamlit Cloud; os.getenv works locally
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        api_key = os.getenv("GROQ_API_KEY")

    return ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=api_key,
        temperature=0.2,
        max_tokens=2048
    )

# ─── SHARED: Load + chunk + index any PDF ────────────────────────────────────

def load_and_index_pdf(pdf_path: str):
    """
    Load a PDF → split into chunks → embed → store in FAISS.
    Returns (vector_store, full_text, page_count)
    full_text is used by summariser and quiz generator (they don't need retrieval)
    vector_store is used by the chat feature
    """
    print(f"\n📄 Loading: {pdf_path}")

    # Load pages
    loader = PyPDFLoader(pdf_path)
    pages  = loader.load()
    print(f"   ✅ {len(pages)} pages loaded")

    # Combine all text (for summarise + quiz which need the whole doc)
    full_text = "\n\n".join([p.page_content for p in pages])

    # Chunk (for chat/retrieval)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(pages)
    print(f"   ✅ {len(chunks)} chunks created")

    # Embed + index
    print("   🔢 Building vector index...")
    vector_store = FAISS.from_documents(chunks, get_embeddings())
    print("   ✅ Vector store ready")

    return vector_store, full_text, len(pages)


# FEATURE 1 — SUMMARISE


def summarise_notes(full_text: str) -> str:
    """
    Takes the full document text and returns a structured summary.
    Uses the LLM directly (no retrieval needed — we send the whole text).
    Truncates to 6000 chars to stay within context window.
    """
    print("\n📝 Generating summary...")

    # Truncate if very long (stays within Groq context limit)
    text_snippet = full_text[:6000]

    prompt = PromptTemplate(
        input_variables=["text"],
        template="""You are a study assistant. Read the following notes and produce a structured summary.

Format your response EXACTLY like this:

## 📌 Summary
One paragraph overview of what this document is about.

## 🔑 Key Concepts
- Concept 1: brief explanation
- Concept 2: brief explanation
- Concept 3: brief explanation
(list all important concepts)

## 📚 Important Terms
- Term: definition
- Term: definition
(list all technical terms with definitions)

## 💡 Key Takeaways
- Takeaway 1
- Takeaway 2
- Takeaway 3

Notes:
{text}

Structured Summary:"""
    )

    llm    = get_llm()
    chain  = prompt | llm
    result = chain.invoke({"text": text_snippet})

    # result is an AIMessage — extract the text content
    summary = result.content
    print("   ✅ Summary generated")
    return summary



# FEATURE 2 — QUIZ GENERATOR

def generate_quiz(full_text: str, num_questions: int = 5) -> list:
    """
    Generates MCQ quiz questions from the document.
    Returns a list of dicts:
    [
      {
        "question": "...",
        "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
        "answer": "A"
      },
      ...
    ]
    """
    print(f"\n🧠 Generating {num_questions} quiz questions...")

    text_snippet = full_text[:5000]

    prompt = PromptTemplate(
        input_variables=["text", "num"],
        template="""You are a quiz generator. Read the notes below and create {num} multiple choice questions.

IMPORTANT: Respond with ONLY a valid JSON array. No explanation, no markdown, no code fences.
Each object must have exactly these keys: "question", "options", "answer"
"options" must be a list of 4 strings starting with A), B), C), D)
"answer" must be just the letter: A, B, C, or D

Example format:
[
  {{
    "question": "What is X?",
    "options": ["A) option1", "B) option2", "C) option3", "D) option4"],
    "answer": "B"
  }}
]

Notes:
{text}

JSON:"""
    )

    llm    = get_llm()
    chain  = prompt | llm
    result = chain.invoke({"text": text_snippet, "num": num_questions})
    raw    = result.content.strip()

    # Clean up any accidental markdown fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        questions = json.loads(raw)
        print(f"   ✅ {len(questions)} questions generated")
        return questions
    except json.JSONDecodeError:
        print("   ⚠️  JSON parse failed — returning empty list")
        return []

# FEATURE 3 — CHAT WITH MEMORY

def build_chat_chain(vector_store):
    """
    Builds a ConversationalRetrievalChain — this is the key difference
    from Project 1. It has MEMORY so follow-up questions work naturally.

    ConversationBufferMemory stores the full chat history and passes it
    to the LLM on every turn so it knows what was said before.
    """
    print("\n💬 Building chat chain with memory...")

    memory = ConversationBufferMemory(
        memory_key="chat_history",      # must match what the chain expects
        return_messages=True,           # stores as message objects (HumanMessage, AIMessage)
        output_key="answer"             # which output to store in memory
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=get_llm(),
        retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        return_source_documents=True,
        verbose=False
    )

    print("   ✅ Chat chain with memory ready")
    return chain


def chat(chain, question: str) -> dict:
    """
    Send a question to the chat chain.
    Returns {"answer": "...", "sources": [...page numbers...]}
    Memory is handled automatically inside the chain.
    """
    result = chain.invoke({"question": question})

    # Extract unique source pages
    sources = []
    seen    = set()
    for doc in result.get("source_documents", []):
        page = doc.metadata.get("page", "?")
        if page not in seen:
            seen.add(page)
            sources.append(page)

    return {
        "answer":  result["answer"],
        "sources": sources
    }


# ─── MAIN: Test all 3 features from terminal ─────────────────────────────────

if __name__ == "__main__":

    PDF_PATH = "sample_docs/sample.pdf"

    if not os.path.exists(PDF_PATH):
        print(f"\n❌ PDF not found at {PDF_PATH}")
        print("   Add any PDF to sample_docs/ and rename it sample.pdf\n")
        exit(1)

    # Load once — reuse across all features
    vector_store, full_text, n_pages = load_and_index_pdf(PDF_PATH)

    # ── Test Feature 1: Summarise ──
    print("\n" + "="*55)
    print("FEATURE 1: SUMMARISE")
    print("="*55)
    summary = summarise_notes(full_text)
    print(summary)

    # ── Test Feature 2: Quiz ──
    print("\n" + "="*55)
    print("FEATURE 2: QUIZ")
    print("="*55)
    questions = generate_quiz(full_text, num_questions=3)
    for i, q in enumerate(questions):
        print(f"\nQ{i+1}: {q['question']}")
        for opt in q['options']:
            print(f"     {opt}")
        print(f"     ✅ Answer: {q['answer']}")

    # ── Test Feature 3: Chat with memory ──
    print("\n" + "="*55)
    print("FEATURE 3: CHAT WITH MEMORY")
    print("="*55)
    chain = build_chat_chain(vector_store)

    test_questions = [
        "What is this document about?",
        "Can you explain that in simpler terms?",   # tests memory — refers to previous answer
        "What are the most important points?"
    ]

    for q in test_questions:
        print(f"\n❓ {q}")
        result = chat(chain, q)
        print(f"💬 {result['answer'][:300]}...")
        print(f"📄 Sources: pages {result['sources']}")

    print("\n🎉 All 3 features working! Ready to build the UI.\n")
