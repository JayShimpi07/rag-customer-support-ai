"""
Workflow Assembly
===================
Builds and compiles the LangGraph workflow.
Assembles all nodes, edges, and conditional routing into an executable graph.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from src.graph.nodes import (
    hitl_node,
    input_processor,
    llm_generator,
    output_formatter,
    quality_checker,
    response_evaluator,
    retrieval_node,
)
from src.graph.routing import (
    route_after_evaluation,
    route_after_input,
    route_after_quality_check,
)
from src.graph.state import GraphState
from src.logger import get_logger

logger = get_logger(__name__)


def build_workflow(with_checkpointer: bool = True):
    """
    Build and compile the RAG workflow graph.

    Graph Structure:
    ┌──────────────────┐
    │  input_processor  │
    └────────┬─────────┘
             │
     ┌───────┼────────────────────┐
     │ (user wants human)        │ (normal)
     ▼                           ▼
    ┌────────┐          ┌─────────────────┐
    │  HITL  │          │ retrieval_node   │
    └───┬────┘          └────────┬────────┘
        │                        │
        │               ┌────────┴────────┐
        │               │ quality_checker  │
        │               └────────┬────────┘
        │                        │
        │         ┌──────────────┼────────────┐
        │         │ (insufficient)            │ (sufficient)
        │         ▼                           ▼
        │    ┌────────┐           ┌───────────────────┐
        │    │  HITL  │           │   llm_generator    │
        │    └───┬────┘           └────────┬──────────┘
        │        │                         │
        │        │                ┌────────┴──────────┐
        │        │                │ response_evaluator │
        │        │                └────────┬──────────┘
        │        │                         │
        │        │          ┌──────────────┼──────────┐
        │        │          │ (low confidence)        │ (good)
        │        │          ▼                         ▼
        │        │     ┌────────┐         ┌──────────────────┐
        │        │     │  HITL  │         │ output_formatter  │
        │        │     └───┬────┘         └────────┬─────────┘
        │        │         │                       │
        ▼        ▼         ▼                       ▼
    ┌──────────────────────────────────────────────────┐
    │                     END                           │
    └──────────────────────────────────────────────────┘

    Args:
        with_checkpointer: Whether to add a memory checkpointer
                          (required for HITL interrupt support).

    Returns:
        Compiled LangGraph graph ready for .invoke() or .stream().
    """
    logger.info("Building RAG workflow graph...")

    # ── Create the StateGraph ─────────────────────────────
    builder = StateGraph(GraphState)

    # ── Register nodes ────────────────────────────────────
    builder.add_node("input_processor", input_processor)
    builder.add_node("retrieval_node", retrieval_node)
    builder.add_node("quality_checker", quality_checker)
    builder.add_node("llm_generator", llm_generator)
    builder.add_node("response_evaluator", response_evaluator)
    builder.add_node("hitl_node", hitl_node)
    builder.add_node("output_formatter", output_formatter)

    # ── Set entry point ───────────────────────────────────
    builder.set_entry_point("input_processor")

    # ── Conditional edge: after input processing ──────────
    builder.add_conditional_edges(
        "input_processor",
        route_after_input,
        {
            "hitl_node": "hitl_node",
            "retrieval_node": "retrieval_node",
            "output_formatter": "output_formatter",
        },
    )

    # ── Fixed edge: retrieval → quality check ─────────────
    builder.add_edge("retrieval_node", "quality_checker")

    # ── Conditional edge: after quality check ─────────────
    builder.add_conditional_edges(
        "quality_checker",
        route_after_quality_check,
        {
            "hitl_node": "hitl_node",
            "llm_generator": "llm_generator",
        },
    )

    # ── Fixed edge: LLM → response evaluator ─────────────
    builder.add_edge("llm_generator", "response_evaluator")

    # ── Conditional edge: after response evaluation ───────
    builder.add_conditional_edges(
        "response_evaluator",
        route_after_evaluation,
        {
            "hitl_node": "hitl_node",
            "output_formatter": "output_formatter",
        },
    )

    # ── HITL → output formatter ───────────────────────────
    builder.add_edge("hitl_node", "output_formatter")

    # ── Output → END ──────────────────────────────────────
    builder.add_edge("output_formatter", END)

    # ── Compile ───────────────────────────────────────────
    compile_kwargs = {}
    if with_checkpointer:
        compile_kwargs["checkpointer"] = MemorySaver()

    graph = builder.compile(**compile_kwargs)

    logger.info("✅ RAG workflow graph compiled successfully")
    return graph
