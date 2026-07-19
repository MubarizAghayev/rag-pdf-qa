"""
Streamlit UI for multi-PDF RAG Q&A.

Run with:
    streamlit run app.py
"""

import os
import tempfile

import streamlit as st
from core import build_vectorstore, get_qa_chain, answer_question

st.set_page_config(page_title="Chat with your PDFs", page_icon="📄", layout="centered")
st.title("📄 Chat with your PDFs")
st.caption("RAG demo powered by Google Gemini + ChromaDB + LangChain")

if not os.environ.get("GEMINI_API_KEY"):
    st.error(
        "GEMINI_API_KEY environment variable is not set. "
        "Get a free key at https://aistudio.google.com/apikey"
    )
    st.stop()

if "chain" not in st.session_state:
    st.session_state.chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

with st.sidebar:
    st.header("1. Upload PDFs")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files", type=["pdf"], accept_multiple_files=True
    )

    current_names = sorted(f.name for f in uploaded_files) if uploaded_files else []

    if uploaded_files and current_names != st.session_state.indexed_files:
        with st.spinner(f"Indexing {len(uploaded_files)} file(s)... (chunking + embedding)"):
            tmp_paths = []
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=f"_{uploaded_file.name}"
                ) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_paths.append(tmp.name)

            persist_dir = tempfile.mkdtemp(prefix="chroma_")
            vectordb = build_vectorstore(tmp_paths, persist_dir)
            st.session_state.chain = get_qa_chain(vectordb)
            st.session_state.indexed_files = current_names
            st.session_state.messages = []

        st.success(f"Indexed {len(uploaded_files)} file(s)")

    if st.session_state.indexed_files:
        st.info("**Active documents:**\n" + "\n".join(f"- {n}" for n in st.session_state.indexed_files))

st.header("2. Ask questions")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state.chain is None:
    st.warning("Upload one or more PDFs in the sidebar to get started.")
else:
    question = st.chat_input("Ask something about your documents...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = answer_question(st.session_state.chain, question)
                if sources:
                    answer += f"\n\n*Sources: {', '.join(sources)}*"
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
