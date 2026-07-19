"""
CLI for RAG multi-PDF Q&A.

Usage:
    python cli.py doc1.pdf
    python cli.py doc1.pdf doc2.pdf doc3.pdf
    python cli.py doc1.pdf doc2.pdf --rebuild   # force re-index

Then ask questions in the terminal. Type 'exit' or 'quit' to stop.
Answers cite which file and page they came from.
"""

import argparse
import os
import sys

from core import build_vectorstore, load_vectorstore, get_qa_chain, answer_question


def main():
    parser = argparse.ArgumentParser(description="Chat with one or more PDFs using Gemini + RAG")
    parser.add_argument("pdf_paths", nargs="+", help="Path(s) to PDF file(s)")
    parser.add_argument(
        "--persist-dir", default="chroma_db", help="Where to store/load the vector DB"
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="Force re-indexing even if a DB exists"
    )
    args = parser.parse_args()

    if not os.environ.get("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY environment variable is not set.")
        print("Get a free key at https://aistudio.google.com/apikey")
        sys.exit(1)

    missing = [p for p in args.pdf_paths if not os.path.exists(p)]
    if missing:
        print(f"ERROR: file(s) not found: {', '.join(missing)}")
        sys.exit(1)

    db_exists = os.path.exists(args.persist_dir) and os.listdir(args.persist_dir)

    if db_exists and not args.rebuild:
        print(f"Loading existing index from '{args.persist_dir}'...")
        vectordb = load_vectorstore(args.persist_dir)
    else:
        names = ", ".join(args.pdf_paths)
        print(f"Indexing {len(args.pdf_paths)} file(s): {names} (this may take a moment)...")
        vectordb = build_vectorstore(args.pdf_paths, args.persist_dir)
        print("Done indexing.")

    chain = get_qa_chain(vectordb)

    print("\nReady. Ask questions about the PDF(s) (type 'exit' to quit).\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if question.lower() in {"exit", "quit"}:
            print("Bye!")
            break
        if not question:
            continue

        answer, sources = answer_question(chain, question)
        print(f"\nAI: {answer}")
        if sources:
            print(f"(sources: {', '.join(sources)})")
        print()


if __name__ == "__main__":
    main()
