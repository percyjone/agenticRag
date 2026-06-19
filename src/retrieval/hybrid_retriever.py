from typing import List, Dict, Any, Optional
from src.retrieval.keyword_search import KeywordSearcher
from src.retrieval.vector_search import VectorSearcher
from config.settings import TOP_K_FUSED


class HybridRetriever:
    """
    Merges results from keyword search (vectorless tier) and
    vector search (embed+tag tier) using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self, keyword_searcher: KeywordSearcher, vector_searcher: VectorSearcher
    ):
        self.keyword_searcher = keyword_searcher
        self.vector_searcher = vector_searcher

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_FUSED,
        filter_metadata: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        kw_results = self.keyword_searcher.search(query, top_k=top_k)
        vec_results = self.vector_searcher.search(
            query, top_k=top_k, filter_metadata=filter_metadata
        )

        fused = _reciprocal_rank_fusion(kw_results, vec_results, top_k)

        return fused

    def retrieve_vectorless(
        self, query: str, top_k: int = TOP_K_FUSED
    ) -> List[Dict[str, Any]]:
        """Search only the vectorless tier."""
        return self.keyword_searcher.search(query, top_k=top_k)

    def retrieve_vector(
        self,
        query: str,
        top_k: int = TOP_K_FUSED,
        filter_metadata: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Search only the embed+tag tier."""
        return self.vector_searcher.search(
            query, top_k=top_k, filter_metadata=filter_metadata
        )


def _reciprocal_rank_fusion(
    kw_results: List[Dict[str, Any]],
    vec_results: List[Dict[str, Any]],
    top_k: int,
    k: int = 60,
) -> List[Dict[str, Any]]:
    """
    Combine two ranked result lists using RRF.
    k is a constant (default 60) that prevents vanishing scores.
    """
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Dict[str, Any]] = {}

    for rank, doc in enumerate(kw_results, start=1):
        key = doc.get("chunk_id") or doc.get("doc_id", "")
        if key:
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            doc_map[key] = doc

    for rank, doc in enumerate(vec_results, start=1):
        key = doc.get("chunk_id") or doc.get("doc_id", "")
        if key:
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            doc_map[key] = doc

    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    fused = [doc_map[k] for k in sorted_keys[:top_k]]
    return fused
