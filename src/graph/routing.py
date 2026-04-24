"""
Conditional Routing Logic
===========================
Defines routing functions for LangGraph conditional edges.
Each router evaluates the current state and returns the next node name.
"""

from __future__ import annotations

from src.graph.state import GraphState
from src.logger import get_logger

logger = get_logger(__name__)


def route_after_input(state: GraphState) -> str:
    """
    Route after input processing.

    Decision:
        - If user explicitly requested a human → HITL
        - Otherwise → proceed to retrieval

    Args:
        state: Current graph state.

    Returns:
        Next node name: "hitl_node" or "retrieval_node"
    """
    needs_escalation = state.get("needs_escalation", False)
    reason = state.get("escalation_reason", "")

    if needs_escalation and reason == "user_requested_human":
        logger.info("[ROUTER] Input → HITL (user requested human)")
        return "hitl_node"

    if state.get("error"):
        logger.info("[ROUTER] Input → Output (error in input)")
        return "output_formatter"

    logger.info("[ROUTER] Input → Retrieval")
    return "retrieval_node"


def route_after_quality_check(state: GraphState) -> str:
    """
    Route after retrieval quality check.

    Decision:
        - If context is insufficient → HITL escalation
        - If context is sufficient → LLM generation

    Args:
        state: Current graph state.

    Returns:
        Next node name: "hitl_node" or "llm_generator"
    """
    needs_escalation = state.get("needs_escalation", False)

    if needs_escalation:
        reason = state.get("escalation_reason", "unknown")
        logger.info(f"[ROUTER] Quality Check → HITL (reason: {reason})")
        return "hitl_node"

    logger.info("[ROUTER] Quality Check → LLM Generator")
    return "llm_generator"


def route_after_evaluation(state: GraphState) -> str:
    """
    Route after LLM response evaluation.

    Decision:
        - If LLM confidence is low → HITL escalation
        - If LLM couldn't answer → HITL escalation
        - If confidence is good → output

    Args:
        state: Current graph state.

    Returns:
        Next node name: "hitl_node" or "output_formatter"
    """
    needs_escalation = state.get("needs_escalation", False)

    if needs_escalation:
        reason = state.get("escalation_reason", "unknown")
        logger.info(f"[ROUTER] Evaluation → HITL (reason: {reason})")
        return "hitl_node"

    logger.info("[ROUTER] Evaluation → Output Formatter")
    return "output_formatter"
