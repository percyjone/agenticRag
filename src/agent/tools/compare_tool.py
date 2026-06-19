from typing import Dict, Any, List
from langchain_core.messages import HumanMessage, SystemMessage
from src.llm.ollama_client import get_llm
from src.llm.prompts import COMPARE_SYSTEM
from src.retrieval.vector_search import VectorSearcher
from src.retrieval.keyword_search import KeywordSearcher
from src.grounding.hallucination_guard import verify_citations


def _get_document_text(
    document_name: str,
    vector_searcher: VectorSearcher,
    keyword_searcher: KeywordSearcher,
) -> tuple:
    """Helper to retrieve document text from either tier."""
    doc = keyword_searcher.get_document_by_filename(document_name)
    if doc:
        return doc.get("full_text", ""), doc["source_filename"]

    chunks = vector_searcher.get_all_chunks_for_document(document_name)
    if chunks:
        chunks.sort(key=lambda c: c["chunk_id"])
        text = "\n\n".join(c["text"] for c in chunks)
        return text, document_name

    return "", document_name


def compare_tool(
    document_names: List[str],
    vector_searcher: VectorSearcher,
    keyword_searcher: KeywordSearcher,
) -> Dict[str, Any]:
    """
    Compare tool: retrieves full content of two or more documents
    and produces a structured comparison.
    """
    comparison_parts = []
    sources = []

    for doc_name in document_names:
        text, filename = _get_document_text(doc_name, vector_searcher, keyword_searcher)
        if text:
            comparison_parts.append(f"--- {filename} ---\n{text}")
            sources.append(
                {"filename": filename, "page": "all", "text_snippet": text[:100]}
            )
        else:
            comparison_parts.append(
                f"--- {filename} ---\n[Document not found in uploaded files]"
            )
            sources.append({"filename": filename, "page": "all", "text_snippet": ""})

    comparison_text = "\n\n".join(comparison_parts)
    doc_list = ", ".join(document_names)

    llm = get_llm()
    messages = [
        SystemMessage(content=COMPARE_SYSTEM.format(comparison_text=comparison_text)),
        HumanMessage(content=f"Compare these documents: {doc_list}"),
    ]
    response = llm.invoke(messages)
    answer = response.content.strip()

    citations_valid = verify_citations(answer, sources)

    return {
        "answer": answer,
        "sources": sources,
        "citations_valid": citations_valid,
    }
