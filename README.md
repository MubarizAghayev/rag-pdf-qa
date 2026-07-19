# Chat with your PDF — RAG demo (Gemini + ChromaDB + LangChain)

A small Retrieval-Augmented Generation (RAG) project: upload a PDF, ask
questions, get answers grounded in the document with page-number citations.

Runs entirely on Google Gemini's free API tier — no cost to run.

## Stack

- **LLM + embeddings:** Google Gemini (`gemini-flash-latest`, `text-embedding-004`)
- **Vector store:** ChromaDB (local, persists to disk)
- **Orchestration:** LangChain
- **Interfaces:** CLI and Streamlit web app (share the same `core.py` logic)

## Setup

1. Get a free Gemini API key: https://aistudio.google.com/apikey (no credit card required)

2. Set it as an environment variable.

   **Windows (PowerShell):**
   ```powershell
   setx GEMINI_API_KEY "your-key-here"
   ```
   Close and reopen your terminal after this.

   **macOS/Linux:**
   ```bash
   export GEMINI_API_KEY="your-key-here"
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### CLI

```bash
python cli.py path/to/document.pdf
```

Multiple files at once:
```bash
python cli.py doc1.pdf doc2.pdf doc3.pdf
```

Ask questions in the terminal. Type `exit` to quit. Re-run with `--rebuild`
to force re-indexing if you change the PDFs. Each answer cites which file
and page it came from.

### Web UI (Streamlit)

```bash
streamlit run app.py
```

Opens in your browser. Upload one or more PDFs in the sidebar (drag multiple
files at once), then chat with them together.

## How it works

1. **Load & split:** the PDF is loaded page by page and split into ~1000-character
   chunks with overlap (so context isn't lost at chunk boundaries).
2. **Embed & store:** each chunk is embedded via Gemini's embedding model and
   stored in a local ChromaDB vector database.
3. **Retrieve:** when you ask a question, the question is embedded too, and
   the most similar chunks (by vector similarity) are retrieved.
4. **Generate:** the retrieved chunks + your question are sent to Gemini,
   which answers grounded in that context — reducing hallucination compared
   to asking the model with no source material.

## Deploying the web UI (Streamlit Community Cloud, free)

1. Push this project to a GitHub repo (public or private).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click "New app", select your repo, branch, and set the main file to `app.py`.
4. Under "Advanced settings" → "Secrets", add:
   ```
   GEMINI_API_KEY = "your-key-here"
   ```
5. Deploy. You'll get a public URL like `https://your-app.streamlit.app`.

Note: `core.py` reads the key via `os.environ.get("GEMINI_API_KEY")`, and
Streamlit Cloud injects secrets as environment variables automatically, so
no code changes are needed to deploy.

## Possible extensions (good for a portfolio write-up)

- Swap ChromaDB for a hosted vector DB (Pinecone, Qdrant Cloud) for a
  production-style deployment.
- Add conversation memory (multi-turn follow-up questions).
- Support more file types: .docx, .txt, .csv.
- Add streaming responses for a more ChatGPT-like feel.
- Swap Gemini for OpenAI/Claude via a config flag to show provider-agnostic design.
