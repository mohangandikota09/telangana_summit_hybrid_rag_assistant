import pickle
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.config import (
    PDF_PATH,
    VECTORSTORE_DIR,
    FAISS_INDEX_DIR,
    BM25_DOCS_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
)


def run_ingestion() -> int:
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"PDF not found at {PDF_PATH}. Make sure the file is inside the 'data/' folder."
        )

    print(f"Loading PDF from {PDF_PATH}...")
    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    if not documents:
        raise ValueError("The PDF loaded with zero pages.")

    print("Applying fixed chunking...")
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were created from the PDF.")

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Creating embeddings and FAISS index for {len(chunks)} chunks...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(FAISS_INDEX_DIR))

    print("Saving chunks for BM25 keyword retriever...")
    with open(BM25_DOCS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print("Ingestion completed successfully!")
    return len(chunks)


if __name__ == "__main__":
    try:
        run_ingestion()
    except Exception as exc:
        print(f"[ERROR] Ingestion failed: {exc}")