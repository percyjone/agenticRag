from typing import Optional
from langchain_ollama import ChatOllama
from config.settings import OLLAMA_BASE_URL, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS

_llm_instance: Optional[ChatOllama] = None


def get_llm() -> ChatOllama:
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = ChatOllama(
            base_url=OLLAMA_BASE_URL,
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            num_predict=LLM_MAX_TOKENS,
        )
    return _llm_instance


def reset_llm():
    global _llm_instance
    _llm_instance = None
