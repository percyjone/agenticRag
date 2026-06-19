import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# --- Ollama ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# --- Chunking ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
MAX_PAGES_VECTORLESS = int(os.getenv("MAX_PAGES_VECTORLESS", "5"))

# --- Retrieval ---
TOP_K_KEYWORD = int(os.getenv("TOP_K_KEYWORD", "5"))
TOP_K_VECTOR = int(os.getenv("TOP_K_VECTOR", "5"))
TOP_K_FUSED = int(os.getenv("TOP_K_FUSED", "5"))

# --- Paths ---
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
CHROMA_DIR = BASE_DIR / "data" / "chroma_store"
DB_PATH = BASE_DIR / "data" / "chat_history.db"
DOC_MANIFEST_PATH = BASE_DIR / "data" / "doc_manifest.json"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# --- LLM Settings ---
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))

# --- Supported doc types ---
DOC_TYPES = [
    "HR Policy",
    "Leave Policy",
    "Travel Policy",
    "IT Security Policy",
    "Training Policy",
    "Employee Handbook",
    "SOP Document",
    "Compliance Document",
    "Other",
]
