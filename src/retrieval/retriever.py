"""
Context Retriever
===================
Retrieves relevant context from the vector store for a given query.
Implements quality evaluation to determine if retrieved context is sufficient.
"""

from typing import Any

from src.config import get_settings
from src.logger import get_logger
from src.vectorstore.chroma_store import ChromaVectorStore

logger = get_logger(__name__)


class ContextRetriever:
    """
    Retrieves and evaluates context from the vector store.

    Performs similarity search and assesses whether the retrieved
    chunks provide sufficient context to answer the query.
    """

    def __init__(self, vector_store: ChromaVectorStore | None = None):
        self.vector_store = vector_store or ChromaVectorStore()
        self.settings = get_settings()
        logger.info("ContextRetriever initialized")

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant context chunks for a query.

        Args:
            query: User's question.
            top_k: Number of results to return.

        Returns:
            List of result dicts with 'content', 'score', 'metadata'.
        """
        top_k = top_k or self.settings.top_k_results
        logger.info(f"Retrieving context | query='{query[:80]}...' top_k={top_k}")

        results = self.vector_store.similarity_search(query=query, top_k=top_k)

        # Filter by similarity threshold
        threshold = self.settings.similarity_threshold
        filtered = [r for r in results if r["score"] >= threshold]

        logger.info(
            f"Retrieved {len(results)} chunks, "
            f"{len(filtered)} above threshold ({threshold})"
        )
        return filtered

    def evaluate_retrieval_quality(
        self,
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Evaluate the quality of retrieved context.

        Determines if the retrieval is sufficient for answering the query
        or if escalation is needed.

        Args:
            results: List of retrieval results with scores.

        Returns:
            Dict with quality assessment:
                - is_sufficient: bool
                - avg_score: float
                - top_score: float
                - reason: str (if insufficient)
        """
        if not results:
            return {
                "is_sufficient": False,
                "avg_score": 0.0,
                "top_score": 0.0,
                "reason": "no_relevant_context",
            }

        scores = [r["score"] for r in results]
        avg_score = sum(scores) / len(scores)
        top_score = max(scores)

        # Insufficient if top score is too low
        if top_score < self.settings.similarity_threshold:
            return {
                "is_sufficient": False,
                "avg_score": round(avg_score, 4),
                "top_score": round(top_score, 4),
                "reason": "low_similarity_score",
            }

        # Insufficient if only one weak result
        if len(results) == 1 and top_score < 0.5:
            return {
                "is_sufficient": False,
                "avg_score": round(avg_score, 4),
                "top_score": round(top_score, 4),
                "reason": "low_similarity_score",
            }

        return {
            "is_sufficient": True,
            "avg_score": round(avg_score, 4),
            "top_score": round(top_score, 4),
            "reason": None,
        }

    def format_context(self, results: list[dict[str, Any]]) -> str:
        """
        Format retrieved chunks into a context string for the LLM.

        Args:
            results: List of retrieval results.

        Returns:
            Formatted context string.
        """
        if not results:
            return "No relevant context found."

        context_parts = []
        for i, result in enumerate(results, 1):
            source = result.get("metadata", {}).get("filename", "Unknown")
            page = result.get("metadata", {}).get("page_number", "?")
            score = result["score"]
            context_parts.append(
                f"[Source {i}: {source}, Page {page}, Relevance: {score:.2f}]\n"
                f"{result['content']}"
            )

        return "\n\n---\n\n".join(context_parts)
