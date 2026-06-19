#!/usr/bin/env python3
"""
CLI tool to bulk-ingest documents without the Streamlit UI.

Usage:
    python scripts/ingest_cli.py <file_or_directory> [--type DOC_TYPE] [--reindex]

Examples:
    python scripts/ingest_cli.py tests/sample_docs/Leave_Policy.txt --type "Leave Policy"
    python scripts/ingest_cli.py tests/sample_docs/ --type "HR Policy"
    python scripts/ingest_cli.py tests/sample_docs/ --reindex
"""

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.pdf_loader import extract_text, count_pages, get_full_text
from src.ingestion.chunker import chunk_document
from src.ingestion.embedder import embed_and_store_chunks, delete_document_from_chroma
from src.ingestion.doc_manager import DocManager
from src.retrieval.keyword_search import KeywordSearcher
from config.settings import MAX_PAGES_VECTORLESS


def ingest_file(
    filepath: Path,
    doc_type: str,
    keyword_searcher: KeywordSearcher,
    doc_manager: DocManager,
):
    """Ingest a single file."""
    print(f"\n{'=' * 60}")
    print(f"Ingesting: {filepath.name}")
    print(f"{'=' * 60}")

    pages = extract_text(str(filepath))
    if not pages:
        print(f"  WARNING: No text extracted from {filepath.name}")
        return

    page_count = count_pages(str(filepath))
    filename = filepath.name

    if page_count <= MAX_PAGES_VECTORLESS:
        full_text = get_full_text(pages)
        doc_entry = {
            "doc_id": filename,
            "source_filename": filename,
            "full_text": full_text,
            "page_count": page_count,
            "doc_type": doc_type,
        }
        keyword_searcher.add_document(doc_entry)
        doc_manager.add_document(
            filename=filename,
            doc_type=doc_type,
            page_count=page_count,
            storage_path="vectorless",
        )
        print(f"  Path: Vectorless (keyword) - {page_count} pages")
    else:
        chunks = chunk_document(pages, filename, doc_type=doc_type)
        stored = embed_and_store_chunks(chunks)
        doc_manager.add_document(
            filename=filename,
            doc_type=doc_type,
            page_count=page_count,
            storage_path="embedded",
        )
        print(f"  Path: Embed+Tag (ChromaDB) - {page_count} pages, {stored} chunks")

    print(f"  Done: {filename}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Bulk ingest documents for the Agentic RAG system"
    )
    parser.add_argument("path", help="File or directory to ingest")
    parser.add_argument(
        "--type",
        default="Other",
        help="Document type (e.g., 'HR Policy', 'Leave Policy')",
    )
    parser.add_argument(
        "--reindex", action="store_true", help="Clear existing data and reingest all"
    )

    args = parser.parse_args()

    doc_manager = DocManager()
    keyword_searcher = KeywordSearcher()

    target_path = Path(args.path)

    if not target_path.exists():
        print(f"Error: Path does not exist: {target_path}")
        sys.exit(1)

    if args.reindex:
        print("Reindex mode: clearing existing data...")
        # Clear keyword searcher docs
        from src.ingestion.embedder import get_or_create_collection

        try:
            collection = get_or_create_collection()
            all_items = collection.get()
            if all_items and all_items["ids"]:
                collection.delete(ids=all_items["ids"])
                print(f"  Cleared {len(all_items['ids'])} chunks from ChromaDB")
        except Exception as e:
            print(f"  Could not clear ChromaDB: {e}")

    files_to_ingest = []
    if target_path.is_file():
        files_to_ingest = [target_path]
    else:
        for ext in ("*.pdf", "*.txt", "*.md"):
            files_to_ingest.extend(target_path.glob(ext))

    if not files_to_ingest:
        print(f"No supported files found at {target_path}")
        sys.exit(0)

    # Load existing vectorless docs into keyword searcher
    for doc in doc_manager.get_all():
        if doc.get("storage_path") == "vectorless":
            fp = Path(doc["filename"])
            if fp.exists():
                text = fp.read_text(encoding="utf-8")
                keyword_searcher.add_document(
                    {
                        "doc_id": doc["filename"],
                        "source_filename": doc["filename"],
                        "full_text": text,
                        "page_count": doc.get("page_count", 1),
                        "doc_type": doc.get("doc_type", "Other"),
                    }
                )

    for fp in files_to_ingest:
        ingest_file(fp, args.type, keyword_searcher, doc_manager)

    print(f"\n{'=' * 60}")
    print(f"Ingestion complete. {len(files_to_ingest)} file(s) processed.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
