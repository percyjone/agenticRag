from typing import Dict, Any, List
from langchain_core.messages import HumanMessage, SystemMessage
from src.llm.ollama_client import get_llm
from src.llm.prompts import SUMMARIZE_SYSTEM
from src.retrieval.vector_search import VectorSearcher
from src.retrieval.keyword_search import KeywordSearcher
from src.grounding.hallucination_guard import verify_citations


def summarize_tool(
    document_name: str,
    vector_searcher: VectorSearcher,
    keyword_searcher: KeywordSearcher,
) -> Dict[str, Any]:
    """
    Summarize tool: retrieves full content of a document (either from
    vectorless tier or embed+tag tier) and produces a structured summary.
    """
    # Try vectorless tier first
    doc = keyword_searcher.get_document_by_filename(document_name)

    document_text = ""
    sources = []

    if doc:
        document_text = doc.get("full_text", "")
        sources.append(
            {
                "filename": doc["source_filename"],
                "page": "all",
                "text_snippet": document_text[:100],
            }
        )
    else:
        # Try vector tier
        chunks = vector_searcher.get_all_chunks_for_document(document_name)
        if chunks:
            chunks.sort(key=lambda c: c["chunk_id"])
            document_text = "\n\n".join(c["text"] for c in chunks)
            for c in chunks:
                sources.append(
                    {
                        "filename": c["source_filename"],
                        "page": c["page_number"],
                        "text_snippet": c["text"][:100],
                    }
                )
        else:
            return {
                "answer": f"Document '{document_name}' was not found in the uploaded documents.",
                "sources": [],
                "citations_valid": True,
            }

    llm = get_llm()
    messages = [
        SystemMessage(
            content=SUMMARIZE_SYSTEM.format(
                document_text=document_text,
                document_name=document_name,
            )
        ),
        HumanMessage(content=f"Please summarize {document_name}"),
    ]
    response = llm.invoke(messages)
    answer = response.content.strip()

    citations_valid = verify_citations(answer, sources)

    return {
        "answer": answer,
        "sources": sources,
        "citations_valid": citations_valid,
    }
