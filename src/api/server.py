"""
FastAPI Server
================
REST API layer for the RAG Customer Support Assistant.
Provides endpoints for querying, document ingestion, HITL management, and health checks.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.config import get_settings
from src.graph.workflow import build_workflow
from src.hitl.hitl_handler import get_hitl_handler
from src.ingestion.chunker import DocumentChunker
from src.ingestion.loader import DocumentLoader
from src.logger import get_logger, setup_logging
from src.models import (
    HealthResponse,
    HITLResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    QueryStatus,
)
from src.vectorstore.chroma_store import ChromaVectorStore

logger = get_logger(__name__)

# ── App Factory ───────────────────────────────────────────


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    setup_logging(log_level=settings.log_level)

    app = FastAPI(
        title="RAG Customer Support Assistant",
        description=(
            "Production-grade RAG system with LangGraph workflow orchestration, "
            "ChromaDB vector storage, and Human-in-the-Loop escalation."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Lazy-load heavy resources ─────────────────────────
    _state: dict[str, Any] = {}

    def get_graph():
        if "graph" not in _state:
            logger.info("Building workflow graph (first request)...")
            _state["graph"] = build_workflow(with_checkpointer=True)
        return _state["graph"]

    def get_vector_store():
        if "vector_store" not in _state:
            _state["vector_store"] = ChromaVectorStore()
        return _state["vector_store"]

    # ══════════════════════════════════════════════════════
    # ENDPOINTS
    # ══════════════════════════════════════════════════════

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check():
        """Check the health status of all system components."""
        components = {"api": "healthy"}

        try:
            vs = get_vector_store()
            stats = vs.get_collection_stats()
            components["vectorstore"] = f"healthy ({stats['document_count']} docs)"
        except Exception as e:
            components["vectorstore"] = f"unhealthy: {str(e)}"

        components["hitl"] = "healthy"

        return HealthResponse(
            status="healthy" if all("healthy" in v for v in components.values()) else "degraded",
            components=components,
        )

    @app.get("/stats", tags=["System"])
    async def system_stats():
        """Get system statistics."""
        try:
            vs = get_vector_store()
            vs_stats = vs.get_collection_stats()
        except Exception:
            vs_stats = {"error": "unavailable"}

        hitl_stats = get_hitl_handler().get_stats()

        return {
            "vectorstore": vs_stats,
            "hitl": hitl_stats,
        }

    @app.post("/query", response_model=QueryResponse, tags=["Query"])
    async def submit_query(request: QueryRequest):
        """
        Submit a query to the RAG system.

        The query flows through the LangGraph workflow:
        Input → Retrieval → Quality Check → LLM Generation → Evaluation → Output.
        May escalate to HITL if confidence is low.
        """
        start_time = time.time()
        thread_id = request.thread_id or str(uuid.uuid4())[:8]

        logger.info(f"[API] Query received: '{request.query[:80]}...' | thread={thread_id}")

        try:
            graph = get_graph()

            # Invoke the graph
            config = {"configurable": {"thread_id": thread_id}}
            result = graph.invoke(
                {"query": request.query},
                config=config,
            )

            elapsed = (time.time() - start_time) * 1000

            # If escalated, create HITL entry
            escalated = result.get("needs_escalation", False)
            escalation_reason = result.get("escalation_reason")
            if escalated:
                handler = get_hitl_handler()
                handler.create_escalation(
                    query=request.query,
                    reason=escalation_reason or "unknown",
                    context=[c.get("content", "") for c in result.get("retrieved_chunks", [])],
                    llm_response=result.get("llm_response"),
                    confidence=result.get("confidence_score", 0.0),
                )

            return QueryResponse(
                query=request.query,
                response=result.get("final_response", "No response generated."),
                status=QueryStatus.ESCALATED if escalated else QueryStatus.ANSWERED,
                confidence=result.get("confidence_score", 0.0),
                sources=result.get("sources", []),
                retrieved_chunks=len(result.get("retrieved_chunks", [])),
                escalated=escalated,
                escalation_reason=escalation_reason,
                processing_time_ms=round(elapsed, 2),
                thread_id=thread_id,
            )

        except Exception as e:
            logger.error(f"[API] Query failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
    async def ingest_document(file: UploadFile = File(...)):
        """
        Upload and ingest a PDF document into the knowledge base.

        The document is loaded, chunked, embedded, and stored in ChromaDB.
        """
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are accepted")

        logger.info(f"[API] Ingesting document: {file.filename}")

        try:
            # Save uploaded file temporarily
            settings = get_settings()
            save_path = Path(settings.knowledge_base_path) / file.filename
            save_path.parent.mkdir(parents=True, exist_ok=True)

            content = await file.read()
            with open(save_path, "wb") as f:
                f.write(content)

            # Load and chunk
            loader = DocumentLoader(settings.knowledge_base_path)
            documents = loader.load_pdf(save_path)

            chunker = DocumentChunker()
            chunks = chunker.chunk_documents(documents)

            # Store in vector DB
            vs = get_vector_store()
            texts = [c.page_content for c in chunks]
            metadatas = [c.metadata for c in chunks]
            ids = [c.metadata.get("chunk_id", str(i)) for i, c in enumerate(chunks)]

            vs.add_documents(texts=texts, metadatas=metadatas, ids=ids)

            return IngestResponse(
                filename=file.filename,
                pages_loaded=len(documents),
                chunks_created=len(chunks),
                message=f"Successfully ingested {file.filename}",
            )

        except Exception as e:
            logger.error(f"[API] Ingestion failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/hitl/pending", tags=["HITL"])
    async def get_pending_escalations():
        """Get all pending HITL escalations awaiting human response."""
        handler = get_hitl_handler()
        return {"escalations": handler.get_pending_escalations()}

    @app.post("/hitl/respond", tags=["HITL"])
    async def submit_hitl_response(response: HITLResponse):
        """Submit a human agent's response for an escalated query."""
        handler = get_hitl_handler()
        success = handler.submit_response(response.thread_id, response.response)

        if not success:
            raise HTTPException(
                status_code=404,
                detail=f"Escalation '{response.thread_id}' not found",
            )

        return {"status": "accepted", "thread_id": response.thread_id}

    return app


# ── Create app instance ──────────────────────────────────
app = create_app()
