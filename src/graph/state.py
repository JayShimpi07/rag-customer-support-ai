"""
Graph State Definition
========================
Defines the shared state object that flows through the LangGraph workflow.
All nodes read from and write updates to this state.
"""

from __future__ import annotations

from typing import Any, TypedDict


class GraphState(TypedDict, total=False):
    """
    Shared state for the RAG workflow graph.

    Each node reads relevant fields, performs work, and returns
    a partial dict to update the state.

    Fields:
        query: The user's original question.
        processed_query: Cleaned/normalized query text.
        query_complexity: Complexity analysis of the query.
        retrieved_chunks: Raw retrieval results from vector store.
        retrieval_quality: Quality assessment of retrieval results.
        formatted_context: Context string formatted for LLM consumption.
        llm_response: Raw LLM generation result.
        confidence_score: Confidence in the generated response (0-1).
        needs_escalation: Whether the query should be escalated to a human.
        escalation_reason: Why the query was escalated.
        human_response: Response provided by a human agent.
        final_response: The final answer to return to the user.
        sources: Source references for the answer.
        error: Error message if something went wrong.
        processing_time_ms: Total processing time in milliseconds.
        metadata: Additional metadata for tracking.
    """

    # ── Input ─────────────────────────────────────────────
    query: str
    processed_query: str
    query_complexity: dict[str, Any]

    # ── Retrieval ─────────────────────────────────────────
    retrieved_chunks: list[dict[str, Any]]
    retrieval_quality: dict[str, Any]
    formatted_context: str

    # ── Generation ────────────────────────────────────────
    llm_response: str
    confidence_score: float

    # ── Escalation ────────────────────────────────────────
    needs_escalation: bool
    escalation_reason: str
    human_response: str

    # ── Output ────────────────────────────────────────────
    final_response: str
    sources: list[str]

    # ── Meta ──────────────────────────────────────────────
    error: str
    processing_time_ms: float
    metadata: dict[str, Any]
