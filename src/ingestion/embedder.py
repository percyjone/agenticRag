from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from langchain_ollama import OllamaEmbeddings
from config.settings import CHROMA_DIR, EMBED_MODEL, OLLAMA_BASE_URL

COLLECTION_NAME = "enterprise_docs"


def get_embedding_function():
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)


def get_chroma_client():
    return chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def get_or_create_collection():
    client = get_chroma_client()
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except ValueError, NotFoundError:
        collection = client.create_collection(COLLECTION_NAME)
    return collection


def embed_and_store_chunks(chunks: List[Dict[str, Any]]) -> int:
    """
    Generate embeddings for chunks and store them in ChromaDB.
    Returns the number of chunks stored.
    """
    embed_fn = get_embedding_function()
    collection = get_or_create_collection()

    texts = [c["text"] for c in chunks]
    ids = [c["chunk_id"] for c in chunks]
    metadatas = [
        {
            "source_filename": c["source_filename"],
            "page_number": str(c["page_number"]),
            "doc_type": c["doc_type"],
            "chunk_id": c["chunk_id"],
        }
        for c in chunks
    ]

    embeddings = embed_fn.embed_documents(texts)

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    return len(chunks)


def delete_document_from_chroma(source_filename: str) -> int:
    """Remove all chunks for a given source file from ChromaDB."""
    collection = get_or_create_collection()
    results = collection.get(where={"source_filename": source_filename})
    if results and results["ids"]:
        collection.delete(ids=results["ids"])
        return len(results["ids"])
    return 0
