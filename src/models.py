"""
Data Models
============
Pydantic schemas and TypedDict definitions for the RAG system.
Provides type safety and validation across all modules.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Enums ─────────────────────────────────────────────────

class EscalationReason(str, Enum):
    """Reasons for HITL escalation."""
    LOW_SIMILARITY = "low_similarity_score"
    NO_CONTEXT = "no_relevant_context"
    LOW_CONFIDENCE = "low_llm_confidence"
    COMPLEX_QUERY = "complex_multi_topic_query"
    EXPLICIT_REQUEST = "user_requested_human"
    GENERATION_ERROR = "llm_generation_error"


class QueryStatus(str, Enum):
    """Status of a query through the pipeline."""
    PENDING = "pending"
    PROCESSING = "processing"
    ANSWERED = "answered"
    ESCALATED = "escalated"
    ERROR = "error"


# ── Document & Chunk Schemas ─────────────────────────────

class DocumentSchema(BaseModel):
    """Schema for a loaded document."""
    doc_id: str = Field(description="Unique document identifier")
    filename: str = Field(description="Source filename")
    content: str = Field(description="Full document text content")
    page_count: int = Field(default=0, description="Number of pages")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    created_at: datetime = Field(default_factory=datetime.now)


class ChunkSchema(BaseModel):
    """Schema for a text chunk after splitting."""
    chunk_id: str = Field(description="Unique chunk identifier")
    doc_id: str = Field(description="Parent document ID")
    content: str = Field(description="Chunk text content")
    chunk_index: int = Field(description="Position in the document")
    page_number: Optional[int] = Field(default=None, description="Source page number")
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A chunk returned from vector search with relevance score."""
    chunk_id: str
    content: str
    score: float = Field(ge=0.0, le=1.0, description="Similarity score")
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Query & Response Schemas ─────────────────────────────

class QueryRequest(BaseModel):
    """Input schema for a user query."""
    query: str = Field(min_length=1, max_length=2000, description="User question")
    thread_id: Optional[str] = Field(default=None, description="Conversation thread ID")
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"json_schema_extra": {"examples": [{"query": "How do I reset my password?"}]}}


class QueryResponse(BaseModel):
    """Output schema for a query response."""
    query: str = Field(description="Original user query")
    response: str = Field(description="Generated answer")
    status: QueryStatus = Field(description="Query processing status")
    confidence: float = Field(ge=0.0, le=1.0, description="Response confidence score")
    sources: list[str] = Field(default_factory=list, description="Source document references")
    retrieved_chunks: int = Field(default=0, description="Number of chunks retrieved")
    escalated: bool = Field(default=False, description="Whether query was escalated to human")
    escalation_reason: Optional[str] = Field(default=None)
    processing_time_ms: float = Field(default=0.0, description="Processing time in milliseconds")
    thread_id: Optional[str] = Field(default=None)


class HITLEscalation(BaseModel):
    """Schema for a HITL escalation event."""
    query: str = Field(description="Escalated query")
    reason: EscalationReason = Field(description="Reason for escalation")
    context: list[str] = Field(default_factory=list, description="Retrieved context chunks")
    similarity_scores: list[float] = Field(default_factory=list)
    llm_response: Optional[str] = Field(default=None, description="LLM's attempted response")
    confidence: float = Field(default=0.0)
    timestamp: datetime = Field(default_factory=datetime.now)


class HITLResponse(BaseModel):
    """Schema for a human agent's response to an escalation."""
    thread_id: str = Field(description="Thread ID of the escalated query")
    response: str = Field(min_length=1, description="Human agent's response")


class IngestResponse(BaseModel):
    """Response schema for document ingestion."""
    filename: str
    pages_loaded: int
    chunks_created: int
    status: str = "success"
    message: str = ""


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "1.0.0"
    components: dict[str, str] = Field(default_factory=dict)
