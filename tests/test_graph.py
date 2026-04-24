"""
Tests for LangGraph workflow nodes and routing logic.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.graph.routing import (
    route_after_evaluation,
    route_after_input,
    route_after_quality_check,
)


class TestRouting:
    """Tests for conditional routing functions."""

    def test_route_after_input_normal(self):
        """Normal query routes to retrieval."""
        state = {"needs_escalation": False, "escalation_reason": ""}
        assert route_after_input(state) == "retrieval_node"

    def test_route_after_input_human_request(self):
        """Human request routes to HITL."""
        state = {"needs_escalation": True, "escalation_reason": "user_requested_human"}
        assert route_after_input(state) == "hitl_node"

    def test_route_after_input_error(self):
        """Error in input routes to output."""
        state = {"needs_escalation": False, "error": "Empty query"}
        assert route_after_input(state) == "output_formatter"

    def test_route_after_quality_sufficient(self):
        """Sufficient context routes to LLM."""
        state = {"needs_escalation": False}
        assert route_after_quality_check(state) == "llm_generator"

    def test_route_after_quality_insufficient(self):
        """Insufficient context routes to HITL."""
        state = {"needs_escalation": True, "escalation_reason": "no_relevant_context"}
        assert route_after_quality_check(state) == "hitl_node"

    def test_route_after_eval_confident(self):
        """High confidence routes to output."""
        state = {"needs_escalation": False}
        assert route_after_evaluation(state) == "output_formatter"

    def test_route_after_eval_low_confidence(self):
        """Low confidence routes to HITL."""
        state = {"needs_escalation": True, "escalation_reason": "low_llm_confidence"}
        assert route_after_evaluation(state) == "hitl_node"


class TestNodes:
    """Tests for individual graph node functions."""

    def test_input_processor_valid_query(self):
        """Input processor handles valid query."""
        from src.graph.nodes import input_processor, set_llm_service

        # Mock LLM service for complexity detection
        mock_llm = MagicMock()
        mock_llm.detect_query_complexity.return_value = {
            "is_complex": False,
            "needs_human": False,
            "reason": None,
        }
        set_llm_service(mock_llm)

        state = {"query": "How do I reset my password?"}
        result = input_processor(state)

        assert "processed_query" in result
        assert result["processed_query"] == "How do I reset my password?"
        assert result["needs_escalation"] is False

    def test_input_processor_empty_query(self):
        """Input processor handles empty query."""
        from src.graph.nodes import input_processor

        state = {"query": ""}
        result = input_processor(state)

        assert "error" in result
        assert result["needs_escalation"] is False

    def test_input_processor_human_request(self):
        """Input processor detects human escalation request."""
        from src.graph.nodes import input_processor, set_llm_service

        mock_llm = MagicMock()
        mock_llm.detect_query_complexity.return_value = {
            "is_complex": False,
            "needs_human": True,
            "reason": "user_requested_human",
        }
        set_llm_service(mock_llm)

        state = {"query": "I want to speak to a human agent"}
        result = input_processor(state)

        assert result["needs_escalation"] is True
        assert result["escalation_reason"] == "user_requested_human"

    def test_quality_checker_sufficient(self):
        """Quality checker passes with good retrieval."""
        from src.graph.nodes import quality_checker

        state = {
            "retrieval_quality": {"is_sufficient": True, "avg_score": 0.7, "top_score": 0.9},
            "query_complexity": {},
            "needs_escalation": False,
        }
        result = quality_checker(state)
        assert result.get("needs_escalation", False) is False

    def test_quality_checker_insufficient(self):
        """Quality checker escalates with poor retrieval."""
        from src.graph.nodes import quality_checker

        state = {
            "retrieval_quality": {"is_sufficient": False, "avg_score": 0.1, "top_score": 0.2, "reason": "low_similarity_score"},
            "query_complexity": {},
            "needs_escalation": False,
        }
        result = quality_checker(state)
        assert result["needs_escalation"] is True

    def test_response_evaluator_high_confidence(self):
        """Response evaluator passes with high confidence."""
        from src.graph.nodes import response_evaluator

        with patch("src.graph.nodes.get_settings") as mock:
            mock.return_value = MagicMock(hitl_confidence_threshold=0.4)

            state = {
                "confidence_score": 0.9,
                "llm_response": "Here is the answer...",
            }
            result = response_evaluator(state)
            assert result["needs_escalation"] is False

    def test_response_evaluator_low_confidence(self):
        """Response evaluator escalates with low confidence."""
        from src.graph.nodes import response_evaluator

        with patch("src.graph.nodes.get_settings") as mock:
            mock.return_value = MagicMock(hitl_confidence_threshold=0.4)

            state = {
                "confidence_score": 0.2,
                "llm_response": "I'm not sure...",
            }
            result = response_evaluator(state)
            assert result["needs_escalation"] is True

    def test_output_formatter(self):
        """Output formatter produces final response."""
        from src.graph.nodes import output_formatter
        import time

        state = {
            "final_response": "Here is your answer.",
            "needs_escalation": False,
            "metadata": {"start_time": time.time()},
        }
        result = output_formatter(state)
        assert result["final_response"] == "Here is your answer."
        assert "processing_time_ms" in result


class TestLLMService:
    """Tests for LLM service response parsing."""

    def test_parse_confidence_high(self):
        """Parse HIGH confidence from LLM response."""
        from src.llm.llm_service import LLMService

        with patch.object(LLMService, "__init__", lambda self, **kwargs: None):
            service = LLMService()
            service.model_name = "test"

            answer, confidence = service._parse_response(
                "The answer is 42.\n\nCONFIDENCE: HIGH"
            )
            assert confidence == 0.9
            assert "42" in answer

    def test_parse_confidence_low(self):
        """Parse LOW confidence from LLM response."""
        from src.llm.llm_service import LLMService

        with patch.object(LLMService, "__init__", lambda self, **kwargs: None):
            service = LLMService()
            service.model_name = "test"

            answer, confidence = service._parse_response(
                "I'm not sure about this.\n\nCONFIDENCE: LOW"
            )
            assert confidence == 0.3

    def test_parse_no_confidence_marker(self):
        """Default confidence when no marker is present."""
        from src.llm.llm_service import LLMService

        with patch.object(LLMService, "__init__", lambda self, **kwargs: None):
            service = LLMService()
            service.model_name = "test"

            answer, confidence = service._parse_response("Just an answer.")
            assert confidence == 0.5

    def test_detect_human_request(self):
        """Detect when user wants to speak to a human."""
        from src.llm.llm_service import LLMService

        with patch.object(LLMService, "__init__", lambda self, **kwargs: None):
            service = LLMService()

            result = service.detect_query_complexity("I want to speak to a human agent")
            assert result["needs_human"] is True

    def test_detect_sensitive_topic(self):
        """Detect sensitive/legal topics."""
        from src.llm.llm_service import LLMService

        with patch.object(LLMService, "__init__", lambda self, **kwargs: None):
            service = LLMService()

            result = service.detect_query_complexity("I want a refund and will file a lawsuit")
            assert result["needs_human"] is True
            assert result["is_complex"] is True
