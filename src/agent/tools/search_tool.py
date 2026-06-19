from typing import List, Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from src.llm.ollama_client import get_llm
from src.llm.prompts import SEARCH_SYSTEM
from src.retrieval.hybrid_retriever import HybridRetriever
from src.grounding.hallucination_guard import verify_citations


def search_tool(
    query: str,
    retriever: HybridRetriever,
    filter_metadata: Dict[str, str] = None,
) -> Dict[str, Any]:
    """
    Search tool: retrieves relevant context using hybrid search,
    then answers the query using only that context.
    """
    results = retriever.retrieve(query, filter_metadata=filter_metadata)

    if not results:
        return {
            "answer": "This information is not available in the uploaded documents.",
            "sources": [],
            "citations_valid": True,
        }

    context_parts = []
    sources = []
    for r in results:
        text = r.get("text", r.get("full_text", ""))
        filename = r.get("source_filename", "unknown")
        page = r.get("page_number", 1)
        context_parts.append(f"(Source: {filename}, page {page})\n{text}")
        sources.append({"filename": filename, "page": page, "text_snippet": text[:100]})

    context_str = "\n\n".join(context_parts)

    llm = get_llm()
    messages = [
        SystemMessage(
            content=SEARCH_SYSTEM.format(context=context_str, question=query)
        ),
        HumanMessage(content=query),
    ]
    response = llm.invoke(messages)
    answer = response.content.strip()

    citations_valid = verify_citations(answer, sources)

    return {
        "answer": answer,
        "sources": sources,
        "citations_valid": citations_valid,
    }
