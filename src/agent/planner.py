import json
import re
from typing import Dict, Any, List
from langchain_core.messages import HumanMessage, SystemMessage
from src.llm.ollama_client import get_llm
from src.llm.prompts import PLANNER_SYSTEM, MERGE_SYSTEM


def create_plan(user_request: str) -> Dict[str, Any]:
    """
    Decompose a complex request into an ordered list of tool calls.
    Returns {"plan": [...], "final_merge_instruction": "..."}
    """
    llm = get_llm()
    messages = [
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(content=user_request),
    ]
    response = llm.invoke(messages)
    raw = response.content.strip()

    json_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group())
            plan = result.get("plan", [])
            merge_instruction = result.get(
                "final_merge_instruction", "Combine the results into a coherent answer."
            )
            return {"plan": plan, "merge_instruction": merge_instruction}
        except json.JSONDecodeError, ValueError:
            pass

    # Fallback: simple single-step plan
    return {
        "plan": [{"step": 1, "tool": "search", "parameters": {"query": user_request}}],
        "merge_instruction": "Answer directly.",
    }


def merge_results(
    merge_instruction: str,
    step_results: List[Dict[str, Any]],
) -> str:
    """
    Merge the outputs from multiple tool executions into one final answer.
    """
    step_texts = []
    for i, sr in enumerate(step_results, start=1):
        tool_name = sr.get("tool", "unknown")
        answer = sr.get("result", {}).get("answer", "No result")
        step_texts.append(f"--- Step {i}: {tool_name} ---\n{answer}")

    step_results_str = "\n\n".join(step_texts)

    llm = get_llm()
    messages = [
        SystemMessage(
            content=MERGE_SYSTEM.format(
                merge_instruction=merge_instruction,
                step_results=step_results_str,
            )
        ),
        HumanMessage(content="Merge the step results into a final answer."),
    ]
    response = llm.invoke(messages)
    return response.content.strip()
