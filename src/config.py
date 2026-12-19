import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PDF_PATH = DATA_DIR / "Invest Telangana Global Summit 2026 Report.pdf"

VECTORSTORE_DIR = BASE_DIR / "vectorstore"
FAISS_INDEX_DIR = VECTORSTORE_DIR / "faiss_index"
BM25_DOCS_PATH = VECTORSTORE_DIR / "bm25_docs.pkl"

# Fixed chunking settings
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Model settings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"
LLM_TEMPERATURE = 0.0

# Retrieval settings
TOP_K = 4
HYBRID_WEIGHTS = [0.5, 0.5]  # [FAISS semantic, BM25 keyword]

GROQ_API_KEY = os.getenv("GROQ_API_KEY")