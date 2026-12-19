import pickle
from typing import Dict, Any

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.config import (
    FAISS_INDEX_DIR,
    BM25_DOCS_PATH,
    EMBEDDING_MODEL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    TOP_K,
    HYBRID_WEIGHTS,
    GROQ_API_KEY,
)


def build_hybrid_retriever() -> EnsembleRetriever:
    if not FAISS_INDEX_DIR.exists() or not BM25_DOCS_PATH.exists():
        raise FileNotFoundError(
            "Vectorstore not found. Run 'python -m src.ingestion' first to build the index."
        )

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.load_local(
        str(FAISS_INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    with open(BM25_DOCS_PATH, "rb") as f:
        chunks = pickle.load(f)

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = TOP_K

    return EnsembleRetriever(
        retrievers=[faiss_retriever, bm25_retriever],
        weights=HYBRID_WEIGHTS,
    )


def answer_query(question: str) -> Dict[str, Any]:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not GROQ_API_KEY:
        raise EnvironmentError(
            "GROQ_API_KEY is missing. Please set it inside your .env file."
        )

    retriever = build_hybrid_retriever()
    docs = retriever.invoke(question)

    context = "\n\n---\n\n".join(doc.page_content for doc in docs)

    prompt = ChatPromptTemplate.from_template(
        """You are a precise assistant for the Invest Telangana Global Summit 2026 Report.
Answer the question using ONLY the context provided below.
If the answer is not present in the context, state that clearly.

Context:
{context}

Question: {question}
Answer:"""
    )

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        groq_api_key=GROQ_API_KEY,
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    return {"answer": answer, "sources": docs}