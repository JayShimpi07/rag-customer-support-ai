"""
LLM Service
=============
Handles interaction with the language model for grounded response generation.
Includes prompt engineering, confidence scoring, and error handling.
"""

import re

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_settings
from src.logger import get_logger

logger = get_logger(__name__)

# ── System Prompt ─────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert customer support assistant. Your role is to provide accurate, 
helpful answers based ONLY on the provided context.

STRICT RULES:
1. ONLY use information from the provided context to answer questions.
2. If the context doesn't contain enough information, say: "I don't have sufficient information to answer this question accurately."
3. NEVER make up or hallucinate information.
4. Be concise but thorough in your responses.
5. Cite the source when possible (e.g., "According to [Source 1]...").
6. If the question is ambiguous, ask for clarification.
7. Maintain a professional, friendly tone.

After your answer, provide a CONFIDENCE ASSESSMENT on a new line:
CONFIDENCE: [HIGH/MEDIUM/LOW]
- HIGH: The context directly answers the question with clear information.
- MEDIUM: The context partially answers the question or requires some inference.
- LOW: The context barely relates to the question or the answer is uncertain."""


class LLMService:
    """
    Language model service for generating grounded responses.

    Uses OpenAI GPT models with structured prompting to ensure
    responses are grounded in retrieved context.
    """

    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.llm_model

        self._llm = ChatOpenAI(
            model=self.model_name,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            api_key=settings.openai_api_key,
            request_timeout=30,
        )

        logger.info(f"LLMService initialized | model={self.model_name}")

    def generate_response(
        self,
        query: str,
        context: str,
    ) -> dict[str, str | float]:
        """
        Generate a grounded response using the LLM.

        Args:
            query: User's question.
            context: Retrieved context formatted as a string.

        Returns:
            Dict with 'response', 'confidence', and 'raw_response'.
        """
        logger.info(f"Generating LLM response | query='{query[:80]}...'")

        user_prompt = f"""CONTEXT:
{context}

QUESTION:
{query}

Provide a clear, accurate answer based on the context above."""

        try:
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]

            response = self._llm.invoke(messages)
            raw_text = response.content

            # Parse confidence from response
            answer, confidence = self._parse_response(raw_text)

            logger.info(f"LLM response generated | confidence={confidence}")

            return {
                "response": answer.strip(),
                "confidence": confidence,
                "raw_response": raw_text,
            }

        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return {
                "response": "I apologize, but I'm unable to process your request at this time.",
                "confidence": 0.0,
                "raw_response": "",
                "error": str(e),
            }

    def _parse_response(self, raw_text: str) -> tuple[str, float]:
        """
        Parse the LLM's response to extract the answer and confidence level.

        Args:
            raw_text: Raw LLM output.

        Returns:
            Tuple of (answer_text, confidence_score).
        """
        # Extract confidence marker
        confidence_map = {"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.3}
        confidence = 0.5  # Default if not parsed

        # Try to find CONFIDENCE: [LEVEL] pattern
        match = re.search(r"CONFIDENCE:\s*(HIGH|MEDIUM|LOW)", raw_text, re.IGNORECASE)
        if match:
            level = match.group(1).upper()
            confidence = confidence_map.get(level, 0.5)
            # Remove the confidence line from the answer
            answer = raw_text[:match.start()].strip()
        else:
            answer = raw_text.strip()

        return answer, confidence

    def detect_query_complexity(self, query: str) -> dict[str, bool | str]:
        """
        Analyze query complexity to determine routing.

        Args:
            query: User's question.

        Returns:
            Dict with complexity indicators.
        """
        indicators = {
            "is_complex": False,
            "is_multi_topic": False,
            "needs_human": False,
            "reason": None,
        }

        # Simple heuristics for complexity detection
        query_lower = query.lower()

        # Multi-topic detection (multiple question marks or 'and' with distinct topics)
        question_marks = query.count("?")
        if question_marks > 1:
            indicators["is_multi_topic"] = True
            indicators["is_complex"] = True
            indicators["reason"] = "complex_multi_topic_query"

        # Explicit human request
        human_keywords = ["speak to", "talk to", "human", "agent", "representative", "escalate", "manager"]
        if any(kw in query_lower for kw in human_keywords):
            indicators["needs_human"] = True
            indicators["reason"] = "user_requested_human"

        # Complaint / sensitive topic detection
        sensitive_keywords = ["lawsuit", "legal", "refund", "complaint", "sue", "discrimination"]
        if any(kw in query_lower for kw in sensitive_keywords):
            indicators["is_complex"] = True
            indicators["needs_human"] = True
            indicators["reason"] = "sensitive_topic"

        # Very short queries are often ambiguous
        if len(query.split()) < 3:
            indicators["is_complex"] = True
            indicators["reason"] = "ambiguous_short_query"

        return indicators
