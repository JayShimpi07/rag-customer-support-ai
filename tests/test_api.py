"""
Tests for the FastAPI endpoints.
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    # Mock heavy dependencies before importing the app
    with patch("src.api.server.build_workflow") as mock_graph, \
         patch("src.api.server.ChromaVectorStore") as mock_vs:

        mock_graph_instance = MagicMock()
        mock_graph_instance.invoke.return_value = {
            "final_response": "Test answer",
            "confidence_score": 0.8,
            "sources": ["test.pdf"],
            "retrieved_chunks": [{"content": "chunk", "score": 0.9}],
            "needs_escalation": False,
            "llm_response": "Test answer",
        }
        mock_graph.return_value = mock_graph_instance

        mock_vs_instance = MagicMock()
        mock_vs_instance.get_collection_stats.return_value = {
            "collection_name": "test_kb",
            "document_count": 42,
            "persist_path": "./test_db",
        }
        mock_vs.return_value = mock_vs_instance

        from src.api.server import create_app
        app = create_app()
        yield TestClient(app)


class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_check(self, client):
        """Health endpoint returns healthy status."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ("healthy", "degraded")
        assert "components" in data


class TestQueryEndpoint:
    """Tests for the /query endpoint."""

    def test_valid_query(self, client):
        """Valid query returns a response."""
        response = client.post(
            "/query",
            json={"query": "How do I reset my password?"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["response"] == "Test answer"
        assert data["confidence"] == 0.8
        assert data["status"] == "answered"

    def test_empty_query(self, client):
        """Empty query returns validation error."""
        response = client.post("/query", json={"query": ""})
        assert response.status_code == 422  # Pydantic validation error

    def test_query_with_thread_id(self, client):
        """Query with thread ID preserves it in response."""
        response = client.post(
            "/query",
            json={"query": "Test question", "thread_id": "my-thread"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["thread_id"] == "my-thread"


class TestIngestEndpoint:
    """Tests for the /ingest endpoint."""

    def test_ingest_non_pdf(self, client):
        """Non-PDF file returns 400 error."""
        import io
        response = client.post(
            "/ingest",
            files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        assert response.status_code == 400


class TestHITLEndpoints:
    """Tests for HITL-related endpoints."""

    def test_get_pending_empty(self, client):
        """No pending escalations returns empty list."""
        response = client.get("/hitl/pending")
        assert response.status_code == 200
        data = response.json()
        assert data["escalations"] == []

    def test_respond_nonexistent(self, client):
        """Responding to nonexistent escalation returns 404."""
        response = client.post(
            "/hitl/respond",
            json={"thread_id": "nonexistent", "response": "Test response"},
        )
        assert response.status_code == 404


class TestStatsEndpoint:
    """Tests for the /stats endpoint."""

    def test_stats(self, client):
        """Stats endpoint returns system statistics."""
        response = client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert "hitl" in data
