# Invest Telangana Global Summit 2026 — Hybrid RAG Assistant

A modular, production-ready **Hybrid Retrieval-Augmented Generation (RAG)** web application built with **LangChain**, **FAISS**, **BM25**, **HuggingFace Embeddings**, **Groq LLM**, and **Streamlit** to query and analyze the *Invest Telangana Global Summit 2026 Report*.

---

## Features

- **Hybrid Retrieval (FAISS + BM25):** Combines dense semantic vector search (`all-MiniLM-L6-v2` via FAISS) with sparse keyword matching (`BM25Retriever`) using LangChain's `EnsembleRetriever` for high accuracy on both conceptual questions and exact figures.
- **Modular Architecture:** Clean separation of configuration (`config.py`), document ingestion (`ingestion.py`), retrieval & generation (`retriever.py`), and UI (`app.py`).
- **Source Grounding:** Displays exact retrieved document chunks alongside page numbers so users can verify every answer directly against the report.
- **Secure Configuration:** Loads API keys safely via environment variables (`.env`) excluded from version control via `.gitignore`.
- **Readable Custom UI:** Built with a warm biscuit-colored background and high-contrast typography in Streamlit.

---

## Tech Stack

- **UI Framework:** Streamlit
- **Orchestration:** LangChain (`langchain-classic`, `langchain-community`, `langchain-groq`, `langchain-huggingface`)
- **Vector Store:** FAISS (`faiss-cpu`)
- **Keyword Search:** BM25 (`rank_bm25`)
- **Embeddings:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
- **LLM:** Groq API (`openai/gpt-oss-20b`)

---

## Project Structure

```text
telangana_summit_hybrid_rag_assistant/
├── data/
│   └── Invest Telangana Global Summit 2026 Report.pdf
├── src/
│   ├── __init__.py
│   ├── config.py          # Paths, chunking settings, and LLM/embedding config
│   ├── ingestion.py       # PDF loading, chunking, FAISS & BM25 indexing
│   └── retriever.py       # Hybrid EnsembleRetriever + Groq LLM answering
├── vectorstore/           # Generated locally (gitignored)
├── app.py                 # Streamlit web application
├── .env                   # API key configuration (gitignored)
├── .gitignore
├── requirements.txt
└── README.md

## Setup & Run (Windows CMD)
1. Install dependencies:
   ```cmd
   pip install -r requirements.txt