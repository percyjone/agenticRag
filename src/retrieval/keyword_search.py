from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
import re


class KeywordSearcher:
    """
    BM25-based keyword search over the vectorless tier
    (documents stored as full text, not chunked/embedded).
    """

    def __init__(self):
        self.documents: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None

    def index_documents(self, docs: List[Dict[str, Any]]) -> None:
        """
        docs: list of dicts with keys:
          doc_id, source_filename, full_text, page_count, doc_type
        """
        self.documents = docs
        self.tokenized_corpus = [_tokenize(d["full_text"]) for d in docs]
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        else:
            self.bm25 = None

    def add_document(self, doc: Dict[str, Any]) -> None:
        if "page_number" not in doc:
            doc["page_number"] = 1
        self.documents.append(doc)
        self.tokenized_corpus.append(_tokenize(doc["full_text"]))
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def remove_document(self, doc_id: str) -> None:
        idx = None
        for i, d in enumerate(self.documents):
            if d["doc_id"] == doc_id:
                idx = i
                break
        if idx is not None:
            self.documents.pop(idx)
            self.tokenized_corpus.pop(idx)
            self.bm25 = (
                BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None
            )

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.bm25 or not self.documents:
            return []

        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        scored = [
            {"score": float(scores[i]), **self.documents[i]}
            for i in range(len(self.documents))
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)

        return scored[:top_k]

    def get_document_by_filename(self, filename: str) -> Optional[Dict[str, Any]]:
        for d in self.documents:
            if d["source_filename"] == filename:
                return d
        return None


def _tokenize(text: str) -> List[str]:
    """Simple tokenizer: lowercase, split on non-alphanumeric."""
    return re.findall(r"\w+", text.lower())
