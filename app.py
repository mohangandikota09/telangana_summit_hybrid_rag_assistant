import streamlit as st
from src.retriever import answer_query

st.set_page_config(
    page_title="Invest Telangana Global Summit 2026 — Hybrid RAG Assistant",
    page_icon="📊",
    layout="wide",
)

# Warm biscuit background theme for readability
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F5E6D3;
        color: #2B2118;
    }
    h1, h2, h3, p, label, .stMarkdown {
        color: #2B2118 !important;
    }
    .stTextInput input {
        background-color: #FFF9F2;
        color: #2B2118;
    }.stButton > button {
        background-color: #2B2118 !important;
        color: #FFF9F2 !important;
        border: none !important;
        padding: 0.5rem 1.5rem !important;
        border-radius: 6px !important;
    }
    .stButton > button p {
        color: #FFF9F2 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Invest Telangana Global Summit 2026")
st.subheader("Hybrid RAG Assistant (FAISS + BM25)")
st.write(
    "Ask about investment commitments, sector breakdowns, MoUs, global partnerships, "
    "or the CURE / PURE / RARE growth framework."
)

question = st.text_input(
    "Enter your question:",
    placeholder="e.g., What is the total investment commitment and which sector led?",
)

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Retrieving relevant sections using hybrid search..."):
            try:
                result = answer_query(question)
                st.markdown("### Answer")
                st.write(result["answer"])

                with st.expander("View Retrieved Source Chunks"):
                    for i, doc in enumerate(result["sources"], start=1):
                        page = doc.metadata.get("page", "N/A")
                        display_page = page + 1 if isinstance(page, int) else page
                        st.markdown(f"**Chunk {i} — Page {display_page}**")
                        st.caption(doc.page_content)
            except Exception as exc:
                st.error(f"Error: {exc}")