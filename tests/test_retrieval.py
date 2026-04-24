"""
Tests for the retrieval module and vector store.
"""

from unittest.mock import MagicMock, patch

import pytest


class TestContextRetriever:
    """Tests for the ContextRetriever class."""

    def _make_retriever(self, mock_results=None):
        """Create a ContextRetriever with mocked vector store."""
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = mock_results or []

        with patch("src.retrieval.retriever.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                top_k_results=5,
                similarity_threshold=0.3,
            )
            from src.retrieval.retriever import ContextRetriever
            retriever = ContextRetriever(vector_store=mock_vs)
        return retriever

    def test_retrieve_with_results(self):
        """Test retrieval returns filtered results above threshold."""
        results = [
            {"content": "Relevant chunk", "score": 0.8, "metadata": {}},
            {"content": "Less relevant", "score": 0.5, "metadata": {}},
            {"content": "Irrelevant", "score": 0.1, "metadata": {}},
        ]
        retriever = self._make_retriever(results)
        filtered = retriever.retrieve("test query")

        # Only results above 0.3 threshold
        assert len(filtered) == 2
        assert all(r["score"] >= 0.3 for r in filtered)

    def test_retrieve_no_results(self):
        """Test retrieval with no results."""
        retriever = self._make_retriever([])
        results = retriever.retrieve("test query")
        assert results == []

    def test_evaluate_quality_sufficient(self):
        """Test quality evaluation with good results."""
        results = [
            {"content": "Good", "score": 0.8, "metadata": {}},
            {"content": "Also good", "score": 0.7, "metadata": {}},
        ]
        retriever = self._make_retriever()
        quality = retriever.evaluate_retrieval_quality(results)

        assert quality["is_sufficient"] is True
        assert quality["top_score"] == 0.8
        assert quality["reason"] is None

    def test_evaluate_quality_insufficient_empty(self):
        """Test quality evaluation with no results."""
        retriever = self._make_retriever()
        quality = retriever.evaluate_retrieval_quality([])

        assert quality["is_sufficient"] is False
        assert quality["reason"] == "no_relevant_context"

    def test_evaluate_quality_insufficient_low_score(self):
        """Test quality evaluation with low scores."""
        results = [
            {"content": "Weak", "score": 0.15, "metadata": {}},
        ]
        retriever = self._make_retriever()
        quality = retriever.evaluate_retrieval_quality(results)

        assert quality["is_sufficient"] is False
        assert quality["reason"] == "low_similarity_score"

    def test_format_context_with_results(self):
        """Test context formatting produces readable output."""
        results = [
            {"content": "Answer text here", "score": 0.85, "metadata": {"filename": "guide.pdf", "page_number": 3}},
        ]
        retriever = self._make_retriever()
        context = retriever.format_context(results)

        assert "Answer text here" in context
        assert "guide.pdf" in context
        assert "0.85" in context

    def test_format_context_empty(self):
        """Test context formatting with no results."""
        retriever = self._make_retriever()
        context = retriever.format_context([])
        assert "No relevant context" in context
