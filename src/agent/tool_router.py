from typing import Dict, Any, List
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_search import VectorSearcher
from src.retrieval.keyword_search import KeywordSearcher
from src.agent.tools.search_tool import search_tool
from src.agent.tools.summarize_tool import summarize_tool
from src.agent.tools.compare_tool import compare_tool
from src.agent.tools.report_tool import report_tool
from src.agent.planner import create_plan, merge_results


class ToolRouter:
    def __init__(
        self,
        retriever: HybridRetriever,
        vector_searcher: VectorSearcher,
        keyword_searcher: KeywordSearcher,
    ):
        self.retriever = retriever
        self.vector_searcher = vector_searcher
        self.keyword_searcher = keyword_searcher

    def execute(
        self,
        intent: str,
        user_query: str,
        detected_info: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        if intent == "search":
            return self._handle_search(user_query)
        elif intent == "summarize":
            return self._handle_summarize(user_query)
        elif intent == "compare":
            return self._handle_compare(user_query)
        elif intent == "report":
            return self._handle_report(user_query)
        elif intent == "multi_step":
            return self._handle_multi_step(user_query)
        else:
            return self._handle_search(user_query)

    def _handle_search(self, query: str) -> Dict[str, Any]:
        result = search_tool(query, self.retriever)
        return {
            "tool_used": "search",
            "intent": "search",
            "result": result,
            "agent_trace": None,
        }

    def _handle_summarize(self, query: str) -> Dict[str, Any]:
        # Try to extract document name from query
        doc_name = self._extract_document_name(query)
        result = summarize_tool(doc_name, self.vector_searcher, self.keyword_searcher)
        return {
            "tool_used": "summarize",
            "intent": "summarize",
            "result": result,
            "agent_trace": None,
        }

    def _handle_compare(self, query: str) -> Dict[str, Any]:
        doc_names = self._extract_document_names(query)
        if len(doc_names) < 2:
            # Fallback: just search
            result = search_tool(query, self.retriever)
            return {
                "tool_used": "search",
                "intent": "compare",
                "result": result,
                "agent_trace": None,
            }
        result = compare_tool(doc_names, self.vector_searcher, self.keyword_searcher)
        return {
            "tool_used": "compare",
            "intent": "compare",
            "result": result,
            "agent_trace": None,
        }

    def _handle_report(self, query: str) -> Dict[str, Any]:
        result = report_tool(self.vector_searcher, self.keyword_searcher)
        return {
            "tool_used": "report",
            "intent": "report",
            "result": result,
            "agent_trace": None,
        }

    def _handle_multi_step(self, query: str) -> Dict[str, Any]:
        plan_data = create_plan(query)
        plan = plan_data.get("plan", [])
        merge_instruction = plan_data.get("merge_instruction", "Combine results.")

        step_results = []
        for step in plan:
            tool_name = step.get("tool", "search")
            params = step.get("parameters", {})
            if tool_name == "search":
                q = params.get("query", query)
                sr = search_tool(q, self.retriever)
            elif tool_name == "summarize":
                doc_name = params.get("document_name", params.get("query", ""))
                sr = summarize_tool(
                    doc_name, self.vector_searcher, self.keyword_searcher
                )
            elif tool_name == "compare":
                docs = params.get("documents", params.get("document_names", []))
                if isinstance(docs, str):
                    docs = [docs]
                sr = compare_tool(docs, self.vector_searcher, self.keyword_searcher)
            elif tool_name == "report":
                sr = report_tool(self.vector_searcher, self.keyword_searcher)
            else:
                sr = search_tool(q := params.get("query", query), self.retriever)

            step_results.append({"tool": tool_name, "result": sr})

        final_answer = merge_results(merge_instruction, step_results)

        return {
            "tool_used": "multi_step",
            "intent": "multi_step",
            "result": {
                "answer": final_answer,
                "sources": [],
                "citations_valid": True,
            },
            "agent_trace": {
                "plan": plan,
                "step_results": step_results,
            },
        }

    def _extract_document_name(self, query: str) -> str:
        """Extract probable document name from the query."""
        q = query.lower()
        # Known document names from manifest
        known_docs = []
        for doc in self.keyword_searcher.documents:
            known_docs.append(doc["source_filename"])

        # Also check vector tier
        try:
            chunks = self.vector_searcher.collection.get()
            if chunks and chunks.get("metadatas"):
                for m in chunks["metadatas"]:
                    fn = m.get("source_filename", "")
                    if fn and fn not in known_docs:
                        known_docs.append(fn)
        except Exception:
            pass

        for doc_name in known_docs:
            name_lower = doc_name.lower().replace(".pdf", "").replace("_", " ")
            if name_lower in q or doc_name.lower().replace(".pdf", "") in q:
                return doc_name

        # Return first available doc or empty
        return known_docs[0] if known_docs else query

    def _extract_document_names(self, query: str) -> List[str]:
        """Extract probable document names for comparison."""
        q = query.lower()
        known_docs = []
        for doc in self.keyword_searcher.documents:
            known_docs.append(doc["source_filename"])
        try:
            chunks = self.vector_searcher.collection.get()
            if chunks and chunks.get("metadatas"):
                for m in chunks["metadatas"]:
                    fn = m.get("source_filename", "")
                    if fn and fn not in known_docs:
                        known_docs.append(fn)
        except Exception:
            pass

        found = []
        for doc_name in known_docs:
            name_lower = doc_name.lower().replace(".pdf", "").replace("_", " ")
            if name_lower in q or doc_name.lower().replace(".pdf", "") in q:
                found.append(doc_name)

        return found
