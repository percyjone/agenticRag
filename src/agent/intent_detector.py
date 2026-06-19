import json
import re
from typing import Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from src.llm.ollama_client import get_llm
from src.llm.prompts import INTENT_DETECTION_SYSTEM


def detect_intent(user_query: str) -> Dict[str, Any]:
    """
    Use the LLM to classify user intent into one of:
    search, summarize, compare, report, multi_step
    """
    llm = get_llm()
    messages = [
        SystemMessage(content=INTENT_DETECTION_SYSTEM),
        HumanMessage(content=user_query),
    ]
    response = llm.invoke(messages)
    raw = response.content.strip()

    # Try to extract JSON from the response
    json_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group())
            # Validate
            intent = result.get("intent", "search")
            confidence = result.get("confidence", 0.5)
            if intent not in ("search", "summarize", "compare", "report", "multi_step"):
                intent = "search"
            return {
                "intent": intent,
                "confidence": max(0.0, min(1.0, float(confidence))),
                "explanation": result.get("explanation", ""),
            }
        except json.JSONDecodeError, ValueError, TypeError:
            pass

    # Fallback: simple keyword matching
    return {
        "intent": _keyword_fallback(user_query),
        "confidence": 0.5,
        "explanation": "Fallback keyword-based classification.",
    }


def _keyword_fallback(query: str) -> str:
    q = query.lower()
    if any(
        w in q
        for w in ["compare", "difference", "similarities", "vs", "versus", "both"]
    ):
        if any(w in q for w in ["summarize", "summary", "overview of"]):
            return "multi_step"
        return "compare"
    if any(w in q for w in ["summarize", "summary", "overview", "brief", "in short"]):
        return "summarize"
    if any(
        w in q for w in ["report", "complete report", "full report", "generate report"]
    ):
        return "report"
    if any(w in q for w in ["and", "then", "after that", "also"]):
        # Could be multi_step if it has multiple requests
        keywords = ["summarize", "compare", "search", "find", "tell", "what", "how"]
        count = sum(1 for k in keywords if k in q)
        if count >= 2:
            return "multi_step"
    return "search"
