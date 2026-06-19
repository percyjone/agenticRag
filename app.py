import streamlit as st
import uuid
import os
from pathlib import Path

from src.ingestion.pdf_loader import (
    extract_text as extract_text_from_pdf,
    count_pages,
    get_full_text,
)
from src.ingestion.chunker import chunk_document
from src.ingestion.embedder import embed_and_store_chunks, delete_document_from_chroma
from src.ingestion.doc_manager import DocManager
from src.retrieval.keyword_search import KeywordSearcher
from src.retrieval.vector_search import VectorSearcher
from src.retrieval.hybrid_retriever import HybridRetriever
from src.agent.intent_detector import detect_intent
from src.agent.tool_router import ToolRouter
from src.grounding.hallucination_guard import verify_citations, strip_invalid_citations
from src.memory.chat_history import ChatHistory
from config.settings import (
    UPLOAD_DIR,
    MAX_PAGES_VECTORLESS,
    DOC_TYPES,
    LLM_MODEL,
    EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic RAG Enterprise Knowledge Assistant",
    page_icon="",
    layout="wide",
)

# ─── Initialize Session State ────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "doc_manager" not in st.session_state:
    st.session_state.doc_manager = DocManager()
if "keyword_searcher" not in st.session_state:
    st.session_state.keyword_searcher = KeywordSearcher()
if "vector_searcher" not in st.session_state:
    st.session_state.vector_searcher = VectorSearcher()
if "hybrid_retriever" not in st.session_state:
    st.session_state.hybrid_retriever = HybridRetriever(
        st.session_state.keyword_searcher,
        st.session_state.vector_searcher,
    )
if "tool_router" not in st.session_state:
    st.session_state.tool_router = ToolRouter(
        st.session_state.hybrid_retriever,
        st.session_state.vector_searcher,
        st.session_state.keyword_searcher,
    )
if "chat_history" not in st.session_state:
    st.session_state.chat_history = ChatHistory()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingestion_log" not in st.session_state:
    st.session_state.ingestion_log = []
if "vectorless_docs" not in st.session_state:
    st.session_state.vectorless_docs = []


def rebuild_retriever():
    """Rebuild keyword searcher index from vectorless docs."""
    st.session_state.keyword_searcher.index_documents(st.session_state.vectorless_docs)


def ingest_pdf(uploaded_file, doc_type: str):
    """Ingest a PDF: route by page count (vectorless vs embed+tag)."""
    filepath = UPLOAD_DIR / uploaded_file.name
    with open(filepath, "wb") as f:
        f.write(uploaded_file.getbuffer())

    pages = extract_text_from_pdf(str(filepath))
    page_count = len(pages)
    filename = uploaded_file.name

    if page_count <= MAX_PAGES_VECTORLESS:
        # Vectorless path
        full_text = get_full_text(pages)
        doc_entry = {
            "doc_id": filename,
            "source_filename": filename,
            "full_text": full_text,
            "page_count": page_count,
            "page_number": 1,
            "doc_type": doc_type,
        }
        st.session_state.vectorless_docs.append(doc_entry)
        rebuild_retriever()
        st.session_state.doc_manager.add_document(
            filename=filename,
            doc_type=doc_type,
            page_count=page_count,
            storage_path="vectorless",
        )
        log_msg = f"{filename} ({page_count} pages) → Vectorless (keyword) path"
        st.session_state.ingestion_log.append(log_msg)
        return log_msg, "vectorless"
    else:
        # Embed+Tag path
        chunks = chunk_document(pages, filename, doc_type=doc_type)
        stored = embed_and_store_chunks(chunks)
        st.session_state.doc_manager.add_document(
            filename=filename,
            doc_type=doc_type,
            page_count=page_count,
            storage_path="embedded",
        )
        log_msg = f"{filename} ({page_count} pages, {stored} chunks) → Embed+Tag (ChromaDB) path"
        st.session_state.ingestion_log.append(log_msg)
        return log_msg, "embedded"


def process_query(user_query: str):
    """Run the full agent pipeline: intent → tool → answer."""
    # Detect intent
    intent_info = detect_intent(user_query)
    intent = intent_info["intent"]
    confidence = intent_info["confidence"]
    explanation = intent_info["explanation"]

    # Execute via tool router
    result = st.session_state.tool_router.execute(intent, user_query, intent_info)

    # Post-process: check citations
    answer = result["result"].get("answer", "")
    sources = result["result"].get("sources", [])
    citations_valid = verify_citations(answer, sources)
    if not citations_valid:
        answer = strip_invalid_citations(answer, sources)

    return {
        "intent": intent,
        "confidence": confidence,
        "explanation": explanation,
        "answer": answer,
        "sources": sources,
        "citations_valid": citations_valid,
        "tool_used": result["tool_used"],
        "agent_trace": result.get("agent_trace"),
    }


# ─── UI ──────────────────────────────────────────────────────────────────────
st.title("Agentic RAG — Enterprise Knowledge Assistant")
st.caption(
    "Upload enterprise documents, ask questions, get grounded answers with citations."
)

tab_upload, tab_chat, tab_reports, tab_history = st.tabs(
    [
        " Upload & Manage",
        " Chat",
        " Reports",
        " History",
    ]
)

# ─── TAB 1: Upload & Manage ─────────────────────────────────────────────────
with tab_upload:
    st.header("Upload Documents")
    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type="pdf",
            accept_multiple_files=True,
        )

    with col2:
        doc_type = st.selectbox("Document Type (tag all uploaded)", DOC_TYPES, index=0)

    if uploaded_files and st.button("Ingest Selected Documents", type="primary"):
        with st.spinner("Ingesting documents..."):
            for uf in uploaded_files:
                msg, path_type = ingest_pdf(uf, doc_type)
                st.success(msg)
            st.rerun()

    st.divider()
    st.header("Ingestion Log")
    if st.session_state.ingestion_log:
        for log in st.session_state.ingestion_log:
            st.code(log, language="text")
    else:
        st.info("No documents ingested yet.")

    st.divider()
    st.header("Document Manifest")
    manifest = st.session_state.doc_manager.get_all()
    if manifest:
        for doc in manifest:
            col_a, col_b, col_c = st.columns([3, 2, 2])
            with col_a:
                st.write(f"**{doc['filename']}**")
            with col_b:
                st.write(f"Type: {doc['doc_type']}")
            with col_c:
                st.write(f"Path: {doc['storage_path']} ({doc['page_count']} pages)")
    else:
        st.info("No documents in manifest.")

# ─── TAB 2: Chat ─────────────────────────────────────────────────────────────
with tab_chat:
    st.header("Chat with your Documents")

    # Display messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("metadata"):
                meta = msg["metadata"]
                with st.expander("Agent Details", expanded=False):
                    st.write(f"**Intent:** {meta.get('intent', '?')}")
                    st.write(f"**Tool Used:** {meta.get('tool_used', '?')}")
                    st.write(f"**Confidence:** {meta.get('confidence', '?')}")
                    st.write(f"**Citations Valid:** {meta.get('citations_valid', '?')}")
                    if meta.get("sources"):
                        st.write("**Sources:**")
                        for s in meta["sources"]:
                            st.write(
                                f"- {s.get('filename', '?')}, page {s.get('page', '?')}"
                            )
                    if meta.get("agent_trace"):
                        with st.expander("Agent Reasoning Trace", expanded=False):
                            st.json(meta["agent_trace"])
            if msg.get("citation_warning"):
                st.warning(msg["citation_warning"])

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = process_query(prompt)

            answer = response["answer"]
            sources = response["sources"]
            citations_valid = response["citations_valid"]

            st.markdown(answer)

            metadata = {
                "intent": response["intent"],
                "tool_used": response["tool_used"],
                "confidence": f"{response['confidence']:.2f}",
                "citations_valid": citations_valid,
                "sources": sources,
                "agent_trace": response.get("agent_trace"),
            }

            with st.expander("Agent Details", expanded=False):
                st.write(f"**Detected Intent:** {response['intent']}")
                st.write(f"**Tool Used:** {response['tool_used']}")
                st.write(f"**Confidence:** {response['confidence']:.2f}")
                st.write(f"**Explanation:** {response['explanation']}")
                st.write(f"**Citations Valid:** {citations_valid}")
                if sources:
                    st.write("**Sources:**")
                    for s in sources:
                        st.write(
                            f"- {s.get('filename', '?')}, page {s.get('page', '?')}"
                        )
                if response.get("agent_trace"):
                    with st.expander(
                        "Agent Reasoning Trace (Multi-Step)", expanded=False
                    ):
                        st.json(response["agent_trace"])

            warning = None
            if not citations_valid:
                warning = "Some citations were stripped because they referenced files not in the retrieved context."
                st.warning(warning)

            # Save to history
            st.session_state.chat_history.add_message(
                session_id=st.session_state.session_id,
                role="user",
                content=prompt,
            )
            st.session_state.chat_history.add_message(
                session_id=st.session_state.session_id,
                role="assistant",
                content=answer,
                metadata=metadata,
            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "metadata": metadata,
                    "citation_warning": warning,
                }
            )

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ─── TAB 3: Reports ─────────────────────────────────────────────────────────
with tab_reports:
    st.header("Generate Enterprise Policy Report")
    st.write(
        "Generate a comprehensive report synthesizing all uploaded HR-related documents."
    )

    if st.button("Generate Full Report", type="primary"):
        with st.spinner("Generating report..."):
            result = st.session_state.tool_router.execute(
                "report", "Generate full report"
            )
            answer = result["result"].get("answer", "")
            sources = result["result"].get("sources", [])

            st.markdown(answer)

            if sources:
                with st.expander("Sources Used", expanded=False):
                    for s in sources:
                        st.write(f"- {s.get('filename', '?')}")

            if result["result"].get("citations_valid"):
                st.success("All citations verified against retrieved context.")
            else:
                st.warning("Some citations could not be verified.")

            # Download as markdown
            report_md = f"# Enterprise Policy Report\n\n{answer}\n\n---\n*Generated by Agentic RAG Enterprise Knowledge Assistant*"
            st.download_button(
                label="Download Report (Markdown)",
                data=report_md,
                file_name="enterprise_policy_report.md",
                mime="text/markdown",
            )

# ─── TAB 4: History ─────────────────────────────────────────────────────────
with tab_history:
    st.header("Chat History")
    sessions = st.session_state.chat_history.get_all_sessions()

    if sessions:
        for sid in sessions:
            with st.expander(f"Session: {sid[:8]}...", expanded=False):
                messages = st.session_state.chat_history.get_session_history(sid)
                for m in messages:
                    role = m["role"]
                    content = m["content"]
                    if role == "user":
                        st.markdown(f"**You:** {content}")
                    else:
                        st.markdown(f"**Assistant:** {content[:200]}...")
                        meta = m.get("metadata", {})
                        if meta:
                            st.caption(
                                f"Intent: {meta.get('intent', '?')} | Tool: {meta.get('tool_used', '?')}"
                            )
                if st.button(f"Delete Session {sid[:8]}...", key=f"del_{sid}"):
                    st.session_state.chat_history.delete_session(sid)
                    st.rerun()
    else:
        st.info("No chat history yet.")

    if sessions and st.button("Clear All History"):
        st.session_state.chat_history.clear_all()
        st.rerun()

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("System Status")
    manifest = st.session_state.doc_manager.get_all()
    st.metric("Documents Ingested", len(manifest))
    st.metric("Vectorless (keyword) Docs", len(st.session_state.vectorless_docs))

    # ChromaDB count
    try:
        collection = st.session_state.vector_searcher.collection
        chroma_count = collection.count()
        st.metric("ChromaDB Chunks", chroma_count)
    except Exception:
        st.metric("ChromaDB Chunks", "? (offline)")

    st.divider()
    st.header("Configuration")
    st.code(
        f"""
LLM: {LLM_MODEL}
Embed: {EMBED_MODEL}
Chunk: {CHUNK_SIZE}t / {CHUNK_OVERLAP}t overlap
Threshold: ≤{MAX_PAGES_VECTORLESS}p → vectorless
        """.strip(),
        language="text",
    )

    st.divider()
    if st.button("Reset Session"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()
