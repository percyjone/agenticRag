from typing import List, Dict, Any, Optional
from src.ingestion.embedder import get_or_create_collection, get_embedding_function
from config.settings import TOP_K_VECTOR


class VectorSearcher:
    """
    Vector similarity search over the embed+tag tier
    (chunked documents stored in ChromaDB).
    """

    def __init__(self):
        self.collection = get_or_create_collection()
        self.embed_fn = get_embedding_function()

    def search(
        self,
        query: str,
        top_k: int = TOP_K_VECTOR,
        filter_metadata: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        query_embedding = self.embed_fn.embed_query(query)

        where_filter = filter_metadata or None

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
        )

        hits = []
        if results and results["ids"]:
            for i in range(len(results["ids"][0])):
                hits.append(
                    {
                        "score": results["distances"][0][i]
                        if results.get("distances")
                        else 0.0,
                        "text": results["documents"][0][i],
                        "source_filename": results["metadatas"][0][i].get(
                            "source_filename", ""
                        ),
                        "page_number": int(
                            results["metadatas"][0][i].get("page_number", 0)
                        ),
                        "doc_type": results["metadatas"][0][i].get("doc_type", ""),
                        "chunk_id": results["ids"][0][i],
                    }
                )
        return hits

    def get_all_chunks_for_document(self, source_filename: str) -> List[Dict[str, Any]]:
        """Retrieve all chunks belonging to a specific source document, ordered by chunk_id."""
        results = self.collection.get(
            where={"source_filename": source_filename},
        )
        chunks = []
        if results and results["ids"]:
            for i in range(len(results["ids"])):
                chunks.append(
                    {
                        "text": results["documents"][i],
                        "source_filename": results["metadatas"][i].get(
                            "source_filename", ""
                        ),
                        "page_number": int(
                            results["metadatas"][i].get("page_number", 0)
                        ),
                        "doc_type": results["metadatas"][i].get("doc_type", ""),
                        "chunk_id": results["ids"][i],
                    }
                )
            chunks.sort(key=lambda c: c["chunk_id"])
        return chunks
