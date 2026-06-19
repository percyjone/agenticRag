from typing import Dict, Any, List
from langchain_core.messages import HumanMessage, SystemMessage
from src.llm.ollama_client import get_llm
from src.llm.prompts import REPORT_SYSTEM
from src.retrieval.vector_search import VectorSearcher
from src.retrieval.keyword_search import KeywordSearcher
from src.grounding.hallucination_guard import verify_citations


def report_tool(
    vector_searcher: VectorSearcher,
    keyword_searcher: KeywordSearcher,
    doc_types: List[str] = None,
) -> Dict[str, Any]:
    """
    Report tool: synthesizes across all uploaded HR-related documents
    to produce a comprehensive enterprise policy report.
    """
    all_content_parts = []
    sources = []
    doc_names = set()

    doc_types = doc_types or [
        "HR Policy",
        "Leave Policy",
        "Travel Policy",
        "Training Policy",
        "Employee Handbook",
    ]

    # Collect from vectorless tier
    for doc in keyword_searcher.documents:
        dt = doc.get("doc_type", "Other")
        if dt in doc_types or not doc_types:
            all_content_parts.append(
                f"--- {doc['source_filename']} ---\n{doc['full_text']}"
            )
            doc_names.add(doc["source_filename"])
            sources.append(
                {
                    "filename": doc["source_filename"],
                    "page": "all",
                    "text_snippet": doc["full_text"][:100],
                }
            )

    # Collect from vector tier (ChromaDB)
    collection_docs = set()
    all_chunks = (
        vector_searcher.collection.get()
        if hasattr(vector_searcher, "collection")
        else {"metadatas": []}
    )
    if all_chunks and all_chunks.get("metadatas"):
        for i, meta in enumerate(all_chunks["metadatas"]):
            fn = meta.get("source_filename", "")
            dt = meta.get("doc_type", "Other")
            if (dt in doc_types or not doc_types) and fn not in collection_docs:
                chunks = vector_searcher.get_all_chunks_for_document(fn)
                if chunks:
                    chunks.sort(key=lambda c: c["chunk_id"])
                    text = "\n\n".join(c["text"] for c in chunks)
                    all_content_parts.append(f"--- {fn} ---\n{text}")
                    doc_names.add(fn)
                    collection_docs.add(fn)
                    sources.append(
                        {
                            "filename": fn,
                            "page": "all",
                            "text_snippet": text[:100],
                        }
                    )

    if not all_content_parts:
        return {
            "answer": "No documents found in the uploaded files to generate a report.",
            "sources": [],
            "citations_valid": True,
        }

    all_content = "\n\n".join(all_content_parts)
    doc_list = ", ".join(sorted(doc_names))

    llm = get_llm()
    messages = [
        SystemMessage(
            content=REPORT_SYSTEM.format(
                document_list=doc_list,
                all_content=all_content,
            )
        ),
        HumanMessage(content="Generate a comprehensive enterprise policy report."),
    ]
    response = llm.invoke(messages)
    answer = response.content.strip()

    citations_valid = verify_citations(answer, sources)

    return {
        "answer": answer,
        "sources": sources,
        "citations_valid": citations_valid,
    }
