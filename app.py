"""
app.py — CLI entry point for "Chat with Your Files"

Usage examples:

  # Ingest a file then start chatting (recursive chunking, default settings)
  python app.py --file report.pdf

  # Ingest with fixed-size chunking and custom chunk parameters
  python app.py --file notes.txt --strategy fixed --chunk-size 800 --overlap 100

  # Chat only (skip ingestion — documents already stored in Atlas)
  python app.py --chat-only

  # Use GPT-5 Mini and retrieve 6 chunks per query
  python app.py --file thesis.docx --model gpt-5-mini --top-k 6
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env BEFORE importing project modules
# that read os.getenv() at import time.
load_dotenv()

from loader import load_file                     # noqa: E402
from chunker import chunk_documents              # noqa: E402
from embedder import build_vector_store, load_vector_store  # noqa: E402
from retriever import build_qa_chain, ask        # noqa: E402


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chat with Your Files — RAG pipeline powered by LangChain, "
                    "OpenAI, and MongoDB Atlas",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Ingestion options ---
    parser.add_argument(
        "--file", "-f",
        type=str,
        default=None,
        help="Path to the file to ingest (PDF, TXT, or DOCX).",
    )
    parser.add_argument(
        "--strategy", "-s",
        choices=["fixed", "recursive"],
        default="recursive",
        help="Chunking strategy: 'fixed' (CharacterTextSplitter) or "
             "'recursive' (RecursiveCharacterTextSplitter).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Maximum characters per chunk.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=150,
        help="Character overlap between consecutive chunks.",
    )

    # --- Retrieval options ---
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of document chunks to retrieve per query.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI chat model (e.g. gpt-4o-mini, gpt-5-mini).",
    )

    # --- Mode ---
    parser.add_argument(
        "--chat-only",
        action="store_true",
        default=False,
        help="Skip ingestion and connect to an existing vector store.",
    )

    # --- MongoDB overrides (optional) ---
    parser.add_argument("--db-name", default="chat_with_files", help="MongoDB database name.")
    parser.add_argument("--collection", default="document_chunks", help="MongoDB collection name.")
    parser.add_argument("--index-name", default="vector_index", help="Atlas Search index name.")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Ingestion pipeline
# ---------------------------------------------------------------------------

def ingest(args: argparse.Namespace):
    """Run the full ingestion pipeline: load → chunk → embed → store."""
    print("\n" + "=" * 60)
    print("  INGESTION PIPELINE")
    print("=" * 60)

    # Step 1: Load the file into LangChain Documents
    documents = load_file(args.file)

    # Step 2: Chunk documents using the chosen strategy
    chunks = chunk_documents(
        documents,
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
    )

    # Step 3: Embed chunks and store in MongoDB Atlas
    vector_store = build_vector_store(
        chunks,
        db_name=args.db_name,
        collection_name=args.collection,
        index_name=args.index_name,
    )

    print("\n[App] Ingestion complete!\n")
    return vector_store


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------

def chat_loop(qa_chain) -> None:
    """Interactive Q&A loop — runs until the user types 'exit'."""
    print("\n" + "=" * 60)
    print("  CHAT WITH YOUR FILES")
    print("  Type your question and press Enter.")
    print("  Type 'exit' or 'quit' to stop.")
    print("=" * 60 + "\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[App] Interrupted. Goodbye!")
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit", "q"}:
            print("[App] Goodbye!")
            break

        # --- Query the RAG chain ---
        try:
            answer, sources = ask(qa_chain, question)
        except Exception as e:
            print(f"[Error] Query failed: {e}\n")
            continue

        # --- Display the answer ---
        print(f"\nAssistant: {answer}\n")

        # --- Display source citations ---
        if sources:
            print("  Sources used:")
            seen = set()
            for meta in sources:
                label = (
                    f"  • {meta.get('source_file', 'unknown')} "
                    f"(chunk #{meta.get('chunk_index', '?')})"
                )
                if label not in seen:
                    print(label)
                    seen.add(label)
            print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Validate: if not chat-only, a file must be supplied
    if not args.chat_only and args.file is None:
        print(
            "[Error] You must provide --file <path> to ingest a document, "
            "or use --chat-only to connect to an existing vector store.\n"
            "Run 'python app.py --help' for usage."
        )
        sys.exit(1)

    if args.file and not Path(args.file).exists():
        print(f"[Error] File not found: {args.file}")
        sys.exit(1)

    # --- Ingestion phase ---
    if args.chat_only:
        print("[App] --chat-only mode: connecting to existing vector store...")
        try:
            vector_store = load_vector_store(
                db_name=args.db_name,
                collection_name=args.collection,
                index_name=args.index_name,
            )
        except Exception as e:
            print(f"[Error] Could not load vector store: {e}")
            sys.exit(1)
    else:
        try:
            vector_store = ingest(args)
        except (FileNotFoundError, ValueError) as e:
            print(f"[Error] {e}")
            sys.exit(1)
        except Exception as e:
            print(f"[Error] Ingestion failed: {e}")
            sys.exit(1)

    # --- Build the Q&A chain ---
    try:
        qa_chain = build_qa_chain(
            vector_store,
            top_k=args.top_k,
            llm_model=args.model,
        )
    except Exception as e:
        print(f"[Error] Failed to build Q&A chain: {e}")
        sys.exit(1)

    # --- Start the interactive chat loop ---
    chat_loop(qa_chain)


if __name__ == "__main__":
    main()
