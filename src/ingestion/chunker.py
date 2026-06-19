from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_document(
    pages: List[Dict[str, Any]],
    source_filename: str,
    doc_type: str = "Other",
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Split a document into overlapping chunks.
    Each chunk is tagged with metadata for later retrieval.

    Returns a list of chunk dicts with keys:
      text, source_filename, page_number, chunk_id, doc_type
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    chunk_counter = 0

    for page in pages:
        page_num = page["page_number"]
        page_text = page["text"]

        page_chunks = splitter.split_text(page_text)
        for pc in page_chunks:
            chunk_counter += 1
            chunks.append(
                {
                    "text": pc,
                    "source_filename": source_filename,
                    "page_number": page_num,
                    "chunk_id": f"{source_filename}_chunk_{chunk_counter}",
                    "doc_type": doc_type,
                }
            )

    return chunks
