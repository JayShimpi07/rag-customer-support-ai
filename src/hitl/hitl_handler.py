"""
HITL Handler
==============
Manages Human-in-the-Loop escalation queue and response integration.
Provides both synchronous (CLI) and asynchronous (API) escalation support.
"""

from __future__ import annotations

import uuid
from collections import OrderedDict
from datetime import datetime
from typing import Any

from src.logger import get_logger
from src.models import EscalationReason, HITLEscalation

logger = get_logger(__name__)


class HITLHandler:
    """
    Manages escalation events and human response integration.

    In CLI mode: escalations are handled inline via console prompts.
    In API mode: escalations are queued and can be retrieved/responded
    to via REST endpoints.
    """

    def __init__(self, max_queue_size: int = 1000):
        # Ordered dict preserves insertion order for FIFO processing
        self._queue: OrderedDict[str, HITLEscalation] = OrderedDict()
        self._responses: dict[str, str] = {}
        self._max_queue_size = max_queue_size
        logger.info(f"HITLHandler initialized | max_queue={max_queue_size}")

    def create_escalation(
        self,
        query: str,
        reason: str,
        context: list[str] | None = None,
        similarity_scores: list[float] | None = None,
        llm_response: str | None = None,
        confidence: float = 0.0,
    ) -> str:
        """
        Create a new escalation event and add it to the queue.

        Args:
            query: The user's query that triggered escalation.
            reason: Reason for escalation.
            context: Retrieved context chunks.
            similarity_scores: Relevance scores for retrieved chunks.
            llm_response: LLM's attempted response (if any).
            confidence: LLM's confidence score.

        Returns:
            Escalation ID for tracking.
        """
        escalation_id = str(uuid.uuid4())[:8]

        # Map string reason to enum
        try:
            reason_enum = EscalationReason(reason)
        except ValueError:
            reason_enum = EscalationReason.LOW_CONFIDENCE

        escalation = HITLEscalation(
            query=query,
            reason=reason_enum,
            context=context or [],
            similarity_scores=similarity_scores or [],
            llm_response=llm_response,
            confidence=confidence,
        )

        # Enforce queue size limit (evict oldest)
        if len(self._queue) >= self._max_queue_size:
            evicted_id, _ = self._queue.popitem(last=False)
            logger.warning(f"Queue full — evicted oldest escalation: {evicted_id}")

        self._queue[escalation_id] = escalation

        logger.info(
            f"[HITL] Escalation created | id={escalation_id}, "
            f"reason={reason_enum.value}, queue_size={len(self._queue)}"
        )
        return escalation_id

    def get_pending_escalations(self) -> list[dict[str, Any]]:
        """Get all pending escalation events."""
        pending = []
        for esc_id, esc in self._queue.items():
            if esc_id not in self._responses:
                pending.append({
                    "escalation_id": esc_id,
                    "query": esc.query,
                    "reason": esc.reason.value,
                    "confidence": esc.confidence,
                    "timestamp": esc.timestamp.isoformat(),
                    "has_llm_draft": bool(esc.llm_response),
                })
        return pending

    def submit_response(self, escalation_id: str, response: str) -> bool:
        """
        Submit a human agent's response for an escalation.

        Args:
            escalation_id: ID of the escalation to respond to.
            response: Human agent's response text.

        Returns:
            True if the response was accepted, False if escalation not found.
        """
        if escalation_id not in self._queue:
            logger.warning(f"[HITL] Escalation not found: {escalation_id}")
            return False

        self._responses[escalation_id] = response
        logger.info(f"[HITL] Human response submitted for escalation {escalation_id}")
        return True

    def get_response(self, escalation_id: str) -> str | None:
        """Get the human response for a given escalation, if available."""
        return self._responses.get(escalation_id)

    def get_stats(self) -> dict[str, int]:
        """Get HITL queue statistics."""
        total = len(self._queue)
        responded = len(self._responses)
        return {
            "total_escalations": total,
            "pending": total - responded,
            "responded": responded,
        }


# ── Singleton ─────────────────────────────────────────────
_handler: HITLHandler | None = None


def get_hitl_handler() -> HITLHandler:
    """Get or create the singleton HITLHandler instance."""
    global _handler
    if _handler is None:
        _handler = HITLHandler()
    return _handler
