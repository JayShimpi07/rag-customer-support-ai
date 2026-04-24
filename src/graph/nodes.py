"""
Graph Nodes
=============
Individual node functions for the LangGraph workflow.
Each node takes the current GraphState, performs work, and returns
a partial state update dict.
"""

from __future__ import annotations

import time
from typing import Any

from src.graph.state import GraphState
from src.llm.llm_service import LLMService
from src.logger import get_logger
from src.retrieval.retriever import ContextRetriever

logger = get_logger(__name__)

# ── Module-level singletons (lazy-loaded) ─────────────────
_retriever: ContextRetriever | None = None
_llm_service: LLMService | None = None


def _get_retriever() -> ContextRetriever:
    """Lazy-load the retriever singleton."""
    global _retriever
    if _retriever is None:
        _retriever = ContextRetriever()
    return _retriever


def _get_llm_service() -> LLMService:
    """Lazy-load the LLM service singleton."""
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service


def set_retriever(retriever: ContextRetriever) -> None:
    """Inject a retriever instance (useful for testing)."""
    global _retriever
    _retriever = retriever


def set_llm_service(llm_service: LLMService) -> None:
    """Inject an LLM service instance (useful for testing)."""
    global _llm_service
    _llm_service = llm_service


# ═══════════════════════════════════════════════════════════
# NODE 1: Input Processor
# ═══════════════════════════════════════════════════════════

def input_processor(state: GraphState) -> dict[str, Any]:
    """
    Validate and preprocess the incoming query.

    - Cleans whitespace and normalizes text
    - Detects query complexity and intent
    - Checks for explicit human escalation requests
    """
    start = time.time()
    query = state.get("query", "").strip()

    logger.info(f"[INPUT] Processing query: '{query[:80]}...'")

    if not query:
        logger.warning("[INPUT] Empty query received")
        return {
            "error": "Empty query. Please provide a question.",
            "needs_escalation": False,
            "final_response": "Please provide a valid question.",
        }

    # Normalize the query
    processed = " ".join(query.split())  # Collapse whitespace

    # Detect complexity
    llm_service = _get_llm_service()
    complexity = llm_service.detect_query_complexity(processed)

    logger.info(f"[INPUT] Complexity analysis: {complexity}")

    return {
        "processed_query": processed,
        "query_complexity": complexity,
        "needs_escalation": complexity.get("needs_human", False),
        "escalation_reason": complexity.get("reason", ""),
        "metadata": {"start_time": start},
    }


# ═══════════════════════════════════════════════════════════
# NODE 2: Retrieval Node
# ═══════════════════════════════════════════════════════════

def retrieval_node(state: GraphState) -> dict[str, Any]:
    """
    Retrieve relevant context chunks from the vector store.

    Uses the processed query to perform similarity search
    and evaluates retrieval quality.
    """
    query = state.get("processed_query", state.get("query", ""))
    logger.info(f"[RETRIEVAL] Searching for: '{query[:80]}...'")

    retriever = _get_retriever()

    try:
        # Perform retrieval
        results = retriever.retrieve(query)

        # Evaluate quality
        quality = retriever.evaluate_retrieval_quality(results)

        # Format context for LLM
        context = retriever.format_context(results)

        # Extract sources
        sources = list({
            r.get("metadata", {}).get("filename", "Unknown")
            for r in results
        })

        logger.info(
            f"[RETRIEVAL] Found {len(results)} relevant chunks | "
            f"quality={quality}"
        )

        return {
            "retrieved_chunks": results,
            "retrieval_quality": quality,
            "formatted_context": context,
            "sources": sources,
        }

    except Exception as e:
        logger.error(f"[RETRIEVAL] Failed: {e}")
        return {
            "retrieved_chunks": [],
            "retrieval_quality": {
                "is_sufficient": False,
                "avg_score": 0.0,
                "top_score": 0.0,
                "reason": "retrieval_error",
            },
            "formatted_context": "",
            "sources": [],
            "error": f"Retrieval error: {str(e)}",
        }


# ═══════════════════════════════════════════════════════════
# NODE 3: Quality Checker
# ═══════════════════════════════════════════════════════════

def quality_checker(state: GraphState) -> dict[str, Any]:
    """
    Evaluate retrieval quality and decide on routing.

    Checks if retrieved context is sufficient for LLM generation
    or if escalation is needed.
    """
    quality = state.get("retrieval_quality", {})
    complexity = state.get("query_complexity", {})

    logger.info(f"[QUALITY] Checking retrieval quality: {quality}")

    # Already flagged for escalation from input processing
    if state.get("needs_escalation"):
        logger.info(f"[QUALITY] Pre-flagged for escalation: {state.get('escalation_reason')}")
        return {}

    # Check retrieval sufficiency
    if not quality.get("is_sufficient", False):
        reason = quality.get("reason", "unknown")
        logger.warning(f"[QUALITY] Insufficient context: {reason}")
        return {
            "needs_escalation": True,
            "escalation_reason": reason,
        }

    return {"needs_escalation": False}


# ═══════════════════════════════════════════════════════════
# NODE 4: LLM Generator
# ═══════════════════════════════════════════════════════════

def llm_generator(state: GraphState) -> dict[str, Any]:
    """
    Generate a grounded response using the LLM.

    Takes the query and formatted context, produces an answer
    with a confidence score.
    """
    query = state.get("processed_query", state.get("query", ""))
    context = state.get("formatted_context", "")

    logger.info(f"[LLM] Generating response for: '{query[:80]}...'")

    llm_service = _get_llm_service()

    try:
        result = llm_service.generate_response(query=query, context=context)

        logger.info(f"[LLM] Response generated | confidence={result['confidence']}")

        return {
            "llm_response": result["response"],
            "confidence_score": result["confidence"],
        }

    except Exception as e:
        logger.error(f"[LLM] Generation failed: {e}")
        return {
            "llm_response": "",
            "confidence_score": 0.0,
            "error": f"LLM generation error: {str(e)}",
            "needs_escalation": True,
            "escalation_reason": "llm_generation_error",
        }


# ═══════════════════════════════════════════════════════════
# NODE 5: Response Evaluator
# ═══════════════════════════════════════════════════════════

def response_evaluator(state: GraphState) -> dict[str, Any]:
    """
    Evaluate the LLM's response quality and confidence.

    Determines if the response is good enough to return
    or if human escalation is needed.
    """
    from src.config import get_settings
    settings = get_settings()

    confidence = state.get("confidence_score", 0.0)
    response = state.get("llm_response", "")

    logger.info(f"[EVALUATOR] Confidence={confidence}, threshold={settings.hitl_confidence_threshold}")

    # Check for low confidence
    if confidence < settings.hitl_confidence_threshold:
        logger.warning(f"[EVALUATOR] Low confidence ({confidence}) — flagging for escalation")
        return {
            "needs_escalation": True,
            "escalation_reason": "low_llm_confidence",
        }

    # Check for empty / "I don't know" responses
    no_info_phrases = [
        "i don't have sufficient information",
        "i cannot answer",
        "i'm unable to",
        "no relevant context",
    ]
    if any(phrase in response.lower() for phrase in no_info_phrases):
        logger.warning("[EVALUATOR] LLM indicated insufficient information")
        return {
            "needs_escalation": True,
            "escalation_reason": "no_relevant_context",
        }

    return {"needs_escalation": False}


# ═══════════════════════════════════════════════════════════
# NODE 6: HITL Node
# ═══════════════════════════════════════════════════════════

def hitl_node(state: GraphState) -> dict[str, Any]:
    """
    Handle human-in-the-loop escalation.

    In CLI mode: prompts for human input directly.
    In API mode: the graph is interrupted and resumed later
    with the human's response via the /hitl/respond endpoint.
    """
    query = state.get("query", "")
    reason = state.get("escalation_reason", "unknown")
    context_chunks = state.get("retrieved_chunks", [])
    llm_attempt = state.get("llm_response", "")

    logger.info(f"[HITL] Escalation triggered | reason={reason}")

    # Display escalation info for the human agent (ASCII-safe for Windows)
    try:
        print("\n" + "=" * 60)
        print("[!] HUMAN ESCALATION REQUIRED")
        print("=" * 60)
        print(f"Query:    {query}")
        print(f"Reason:   {reason}")
        if llm_attempt:
            print(f"AI Draft: {llm_attempt[:200]}...")
        print(f"Context:  {len(context_chunks)} chunks retrieved")
        print("=" * 60)
    except (UnicodeEncodeError, OSError):
        # Gracefully handle encoding issues on Windows
        logger.info(f"[HITL] Escalation display skipped (encoding issue)")

    # In interactive mode, get human input
    # In non-interactive mode (Streamlit/API), skip to fallback
    human_response = ""
    try:
        import sys
        if sys.stdin and sys.stdin.isatty():
            human_response = input("\nHuman Agent Response (or 'skip' to use AI draft): ").strip()
    except (EOFError, KeyboardInterrupt, OSError):
        human_response = ""

    if human_response.lower() == "skip" and llm_attempt:
        return {
            "human_response": "",
            "final_response": llm_attempt,
        }

    if human_response:
        logger.info("[HITL] Human response received")
        return {
            "human_response": human_response,
            "final_response": human_response,
        }

    # Fallback if no human input
    return {
        "human_response": "",
        "final_response": (
            "I apologize, but I'm unable to fully answer your question. "
            "Your query has been escalated to a human agent who will respond shortly."
        ),
    }


# ═══════════════════════════════════════════════════════════
# NODE 7: Output Formatter
# ═══════════════════════════════════════════════════════════

def output_formatter(state: GraphState) -> dict[str, Any]:
    """
    Format the final response for delivery to the user.

    Compiles the response, sources, confidence, and timing information.
    """
    start_time = state.get("metadata", {}).get("start_time", time.time())
    elapsed = (time.time() - start_time) * 1000  # Convert to ms

    # Determine final response
    final = state.get("final_response", "") or state.get("llm_response", "")

    if not final:
        final = "I'm sorry, I couldn't generate a response. Please try rephrasing your question."

    logger.info(
        f"[OUTPUT] Response ready | "
        f"escalated={state.get('needs_escalation', False)} | "
        f"time={elapsed:.0f}ms"
    )

    return {
        "final_response": final,
        "processing_time_ms": round(elapsed, 2),
    }
