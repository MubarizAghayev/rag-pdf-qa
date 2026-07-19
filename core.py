"""
Core RAG (Retrieval-Augmented Generation) logic for multi-PDF Q&A.
Uses Google Gemini (free tier) for both embeddings and chat, with ChromaDB
as the local vector store. Shared by cli.py and app.py.
"""

import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-flash-latest"


def _get_embeddings():
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable not set. "
            "Get a free key at https://aistudio.google.com/apikey"
        )
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=GEMINI_API_KEY)


def build_vectorstore(pdf_paths, persist_dir: str = "chroma_db") -> Chroma:
    """
    Load one or more PDFs, split into chunks, embed, and store in a local
    ChromaDB. Each chunk is tagged with its source filename so answers can
    cite which document they came from.

    pdf_paths: a single path (str) or a list of paths.
    """
    if isinstance(pdf_paths, str):
        pdf_paths = [pdf_paths]

    all_docs = []
    for path in pdf_paths:
        loader = PyPDFLoader(path)
        docs = loader.load()
        filename = Path(path).name
        for doc in docs:
            doc.metadata["source"] = filename  # clean filename, not full path
        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(all_docs)

    embeddings = _get_embeddings()
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
    )
    return vectordb


def add_to_vectorstore(vectordb: Chroma, pdf_paths) -> Chroma:
    """Add one or more additional PDFs to an existing vector store."""
    if isinstance(pdf_paths, str):
        pdf_paths = [pdf_paths]

    all_docs = []
    for path in pdf_paths:
        loader = PyPDFLoader(path)
        docs = loader.load()
        filename = Path(path).name
        for doc in docs:
            doc.metadata["source"] = filename
        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(all_docs)
    vectordb.add_documents(chunks)
    return vectordb


def load_vectorstore(persist_dir: str = "chroma_db") -> Chroma:
    """Load an already-built ChromaDB from disk."""
    embeddings = _get_embeddings()
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)


def get_qa_chain(vectordb: Chroma, k: int = 4) -> RetrievalQA:
    """Build a RetrievalQA chain on top of a vector store."""
    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=GEMINI_API_KEY,
        temperature=0.2,
    )
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
    )
    chain._vectordb = vectordb  # stashed for citation filtering in answer_question
    return chain


def answer_question(chain: RetrievalQA, question: str, relative_margin: float = 1.15):
    """
    Run a question through the chain.
    Returns (answer, sources) where sources is a sorted list of
    "filename (page N)" strings.

    Citations are filtered using *relative* distance: a chunk is only cited
    if its distance to the query is within `relative_margin` of the closest
    chunk's distance. This keeps citations honest when multiple PDFs are
    loaded — a chunk from an unrelated document will usually be noticeably
    farther than the best match, even if it was pulled in to fill out top-k.
    """
    result = chain.invoke({"query": question})
    answer = result["result"]
    source_docs = result.get("source_documents", [])

    vectordb = getattr(chain, "_vectordb", None)
    if vectordb is not None and source_docs:
        scored = vectordb.similarity_search_with_score(question, k=len(source_docs) * 2)
        if scored:
            best_distance = min(dist for _, dist in scored)
            allowed = {
                doc.page_content
                for doc, dist in scored
                if dist <= best_distance * relative_margin
            }
            source_docs = [d for d in source_docs if d.page_content in allowed]

    sources = sorted({
        f"{doc.metadata.get('source', 'unknown')} (page {doc.metadata.get('page', '?')})"
        for doc in source_docs
    })
    return answer, sources

