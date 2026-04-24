"""
RAG Customer Support Assistant — Streamlit UI
================================================
A clean, modern web interface for interacting with the RAG system.
Provides document upload, querying, and HITL management.

Run with: streamlit run streamlit_app.py
"""

import os
import time

import streamlit as st

# ── Page Configuration ────────────────────────────────────
st.set_page_config(
    page_title="RAG Support Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        max-width: 1200px;
        padding-top: 2rem;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .main-header h1 { margin: 0; font-size: 2rem; }
    .main-header p { margin: 0.5rem 0 0 0; opacity: 0.9; font-size: 1rem; }

    /* Chat message styling */
    .user-msg {
        background: #e3f2fd;
        padding: 1rem;
        border-radius: 12px 12px 4px 12px;
        margin: 0.5rem 0;
        border-left: 4px solid #1976d2;
    }
    .bot-msg {
        background: #f3e5f5;
        padding: 1rem;
        border-radius: 12px 12px 12px 4px;
        margin: 0.5rem 0;
        border-left: 4px solid #7b1fa2;
    }
    .escalation-msg {
        background: #fff3e0;
        padding: 1rem;
        border-radius: 12px;
        margin: 0.5rem 0;
        border-left: 4px solid #f57c00;
    }

    /* Stats cards */
    .stat-card {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .stat-card h3 { margin: 0; color: #667eea; font-size: 1.8rem; }
    .stat-card p { margin: 0; color: #666; font-size: 0.85rem; }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Helper Functions ──────────────────────────────────────

def init_session():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "graph" not in st.session_state:
        st.session_state.graph = None
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None


def load_graph():
    """Lazy-load the LangGraph workflow."""
    if st.session_state.graph is None:
        with st.spinner("🔧 Initializing RAG pipeline..."):
            from src.graph.workflow import build_workflow
            from src.logger import setup_logging
            from src.config import get_settings
            settings = get_settings()
            setup_logging(log_level=settings.log_level)
            st.session_state.graph = build_workflow(with_checkpointer=True)
    return st.session_state.graph


def load_vector_store():
    """Lazy-load the vector store."""
    if st.session_state.vector_store is None:
        from src.vectorstore.chroma_store import ChromaVectorStore
        st.session_state.vector_store = ChromaVectorStore()
    return st.session_state.vector_store


# ── Initialize ────────────────────────────────────────────
init_session()

# ── Header ────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🤖 RAG Customer Support Assistant</h1>
    <p>Powered by LangGraph · ChromaDB · Human-in-the-Loop</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    # API Key
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Required for LLM generation",
    )
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    st.divider()

    # Document Upload
    st.header("📄 Document Upload")
    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="Upload a knowledge base PDF for the RAG system",
    )

    if uploaded_file and st.button("📥 Ingest Document", use_container_width=True):
        with st.spinner("Processing document..."):
            try:
                from src.ingestion.loader import DocumentLoader
                from src.ingestion.chunker import DocumentChunker
                from src.config import get_settings
                from pathlib import Path

                settings = get_settings()

                # Save uploaded file
                save_path = Path(settings.knowledge_base_path) / uploaded_file.name
                save_path.parent.mkdir(parents=True, exist_ok=True)
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getvalue())

                # Process
                loader = DocumentLoader(settings.knowledge_base_path)
                docs = loader.load_pdf(save_path)

                chunker = DocumentChunker()
                chunks = chunker.chunk_documents(docs)

                vs = load_vector_store()
                texts = [c.page_content for c in chunks]
                metadatas = [c.metadata for c in chunks]
                ids = [c.metadata.get("chunk_id", str(i)) for i, c in enumerate(chunks)]
                vs.add_documents(texts=texts, metadatas=metadatas, ids=ids)

                st.success(f"✅ Ingested {len(docs)} pages → {len(chunks)} chunks")

            except Exception as e:
                st.error(f"❌ Ingestion failed: {e}")

    st.divider()

    # Stats
    st.header("📊 System Stats")
    if st.button("Refresh Stats", use_container_width=True):
        try:
            vs = load_vector_store()
            stats = vs.get_collection_stats()
            st.metric("Documents in DB", stats["document_count"])
            st.metric("Collection", stats["collection_name"])
        except Exception as e:
            st.warning(f"Could not load stats: {e}")

    st.divider()

    # Clear chat
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Chat Interface ────────────────────────────────────────

# Display chat history
for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]

    if role == "user":
        st.markdown(f'<div class="user-msg">🔹 <strong>You:</strong> {content}</div>', unsafe_allow_html=True)
    elif role == "escalation":
        st.markdown(f'<div class="escalation-msg">⚠️ <strong>Escalated:</strong> {content}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bot-msg">🤖 <strong>Assistant:</strong> {content}</div>', unsafe_allow_html=True)

        # Show metadata if available
        meta = msg.get("metadata", {})
        if meta:
            cols = st.columns(4)
            with cols[0]:
                st.caption(f"Confidence: {meta.get('confidence', 0):.0%}")
            with cols[1]:
                st.caption(f"Sources: {meta.get('sources', 'N/A')}")
            with cols[2]:
                st.caption(f"Chunks: {meta.get('chunks', 0)}")
            with cols[3]:
                st.caption(f"Time: {meta.get('time_ms', 0):.0f}ms")

# ── Query Input ───────────────────────────────────────────
query = st.chat_input("Ask a question about your documents...")

if query:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})

    # Process query
    with st.spinner("🔍 Searching knowledge base..."):
        try:
            import uuid
            graph = load_graph()
            thread_id = str(uuid.uuid4())[:8]
            config = {"configurable": {"thread_id": thread_id}}

            start = time.time()
            result = graph.invoke({"query": query}, config=config)
            elapsed = (time.time() - start) * 1000

            response = result.get("final_response", "No response generated.")
            confidence = result.get("confidence_score", 0.0)
            sources = result.get("sources", [])
            escalated = result.get("needs_escalation", False)
            chunks_count = len(result.get("retrieved_chunks", []))

            if escalated:
                st.session_state.messages.append({
                    "role": "escalation",
                    "content": f"Query escalated: {result.get('escalation_reason', 'unknown')}",
                })

            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "metadata": {
                    "confidence": confidence,
                    "sources": ", ".join(sources) if sources else "N/A",
                    "chunks": chunks_count,
                    "time_ms": elapsed,
                },
            })

        except Exception as e:
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"❌ Error: {str(e)}",
            })

    st.rerun()
