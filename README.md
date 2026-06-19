# Agentic RAG Enterprise Knowledge Assistant

An enterprise-grade **Agentic RAG** system that lets users upload policy documents (HR, Leave, Travel, IT Security, etc.) and ask complex questions. The system detects intent, routes to the right tool, retrieves only from uploaded documents, and delivers grounded, cited answers — no hallucinations.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────┐
│     Intent Detection        │ ← LangChain + Ollama LLM
│  (search/summarize/compare/ │
│   report/multi_step)        │
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│       Tool Router           │
└──┬──────────┬───────────┬───┘
   │          │           │
   ▼          ▼           ▼
┌──────┐ ┌────────┐ ┌─────────┐
│Search│ │Summarize│ │ Compare │  ← Each tool uses Hybrid Retriever
│ Tool │ │  Tool   │ │  Tool   │
└──┬───┘ └───┬────┘ └──┬──────┘
   │         │         │
   ▼         ▼         ▼
┌─────────────────────────────┐
│    Hybrid Retriever (RRF)   │ ← LlamaIndex-style indexing
│  ┌───────────────────────┐  │    + LangChain agent layer
│  │  Keyword (BM25)       │  │
│  │  Vector (ChromaDB)    │  │
│  └───────────────────────┘  │
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│    LLM (Ollama) + Prompts   │ ← Grounded generation
│    + Hallucination Guard    │    + citation verification
└─────────────┬───────────────┘
              │
              ▼
      Cited Answer + Sources
```

### Framework Division

| Layer | Framework | Responsibility |
|-------|-----------|----------------|
| **Indexing / Retrieval** | **LlamaIndex-style** (via LangChain components) | Document loading, chunking, embedding, ChromaDB vector index, keyword (BM25) index |
| **Agent / Orchestration** | **LangChain** | Intent detection, tool routing, multi-step planning, prompt templates, final answer generation |

This project uses **both** LangChain (for the agent layer) and LlamaIndex-style patterns (for the indexing/retrieval layer), with a clear separation: LangChain owns the orchestration, while the indexing layer follows patterns inspired by LlamaIndex.

---

## Setup

### 1. Install Ollama

```bash
# Visit https://ollama.com or use:
curl -fsSL https://ollama.com/install.sh | sh

# Pull models
ollama pull qwen2.5:7b        # LLM for inference
ollama pull nomic-embed-text   # Embedding model
```

### 2. Python Environment

```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure

Copy `.env.example` to `.env` and adjust if needed:

```bash
cp .env.example .env
```

Default settings work with local Ollama. Change `LLM_MODEL` if you prefer `llama3.1:8b`.

### 4. Run

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## Usage

### Upload Documents
1. Go to the **Upload & Manage** tab.
2. Select PDF or text files.
3. Choose a document type (HR Policy, Leave Policy, etc.).
4. Click **Ingest Selected Documents**.
5. Watch the ingestion log — each document is routed to **Vectorless** (≤5 pages, keyword search) or **Embed+Tag** (>5 pages, ChromaDB chunks).

### Ask Questions (Chat)
Go to the **Chat** tab and ask anything:
- **Search:** "How many casual leaves are allowed?"
- **Summarize:** "Summarize the Leave Policy"
- **Compare:** "Compare Leave Policy and Travel Policy"
- **Report:** "Create a complete HR report"
- **Multi-step:** "Summarize Employee Handbook and compare it with Leave Policy"

Each answer includes citations (filename + page number). For multi-step queries, expand the "Agent Reasoning Trace" to see the plan.

### Generate Reports
The **Reports** tab creates a comprehensive enterprise policy report synthesizing all HR-related documents. Downloadable as Markdown.

---

## CLI Ingestion

```bash
# Ingest a single file
python scripts/ingest_cli.py tests/sample_docs/Leave_Policy.txt --type "Leave Policy"

# Ingest a directory
python scripts/ingest_cli.py tests/sample_docs/ --type "HR Policy"

# Reindex (clear and reingest)
python scripts/ingest_cli.py tests/sample_docs/ --reindex
```

---

## Resume Bullet

> Built an Agentic RAG system with hybrid retrieval, dynamic tool routing, document comparison, report generation, multi-step reasoning, ChromaDB vector search, and hallucination prevention using LangChain and Ollama.

---

## Project Structure

```
agentic-rag-assistant/
├── app.py                      # Streamlit entrypoint
├── requirements.txt
├── .env.example
├── README.md
├── config/
│   └── settings.py             # Model names, chunk size, paths, thresholds
├── data/
│   ├── uploads/                # Raw uploaded files
│   └── chroma_store/           # Persistent ChromaDB
├── src/
│   ├── ingestion/
│   │   ├── pdf_loader.py       # PDF & text file extraction
│   │   ├── chunker.py          # Document chunking
│   │   ├── embedder.py         # Ollama embeddings + ChromaDB
│   │   └── doc_manager.py      # Document manifest
│   ├── retrieval/
│   │   ├── keyword_search.py   # BM25 keyword search
│   │   ├── vector_search.py    # ChromaDB vector search
│   │   └── hybrid_retriever.py # RRF fusion
│   ├── agent/
│   │   ├── intent_detector.py  # LLM-based intent classification
│   │   ├── tool_router.py      # Routes intent → tool
│   │   ├── planner.py          # Multi-step reasoning
│   │   └── tools/
│   │       ├── search_tool.py
│   │       ├── summarize_tool.py
│   │       ├── compare_tool.py
│   │       └── report_tool.py
│   ├── llm/
│   │   ├── ollama_client.py    # LangChain Ollama wrapper
│   │   └── prompts.py          # All centralized prompt templates
│   ├── grounding/
│   │   └── hallucination_guard.py  # Citation verification
│   └── memory/
│       └── chat_history.py     # SQLite chat persistence
├── tests/
│   └── sample_docs/            # 4 synthetic policy documents
└── scripts/
    └── ingest_cli.py           # CLI bulk ingestion
```

---

## Phase 2 (Stretch Goals)

- User authentication with roles/departments
- Persistent multi-session chat history across logins
- Cross-document contradiction detection
- Policy gap analysis
- Evaluation dashboard (latency, chunk counts, hallucination rate)
- Lightweight knowledge graph entity extraction
