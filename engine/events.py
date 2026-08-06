from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class EventType(str, Enum):
    SLOT_FILLED = "slot_filled"
    SLOT_NEEDS_CLARIFICATION = "slot_needs_clarification"
    SLOT_DEFERRED = "slot_deferred"
    SLOT_REFUSED = "slot_refused"
    SLOT_NOT_APPLICABLE = "slot_not_applicable"
    LLM_RETRY = "llm_retry"
    LLM_ERROR = "llm_error"
    LANGUAGE_CHANGED = "language_changed"
    KNOWLEDGE_RETRIEVED = "knowledge_retrieved"
    CONVERSATION_COMPLETED = "conversation_completed"
    FINAL_SYNTHESIS_FAILED = "final_synthesis_failed"


class ConversationEvent(BaseModel):
    """The observability + test backbone: every state transition the engine makes
    is emitted as one of these, so behaviour can be asserted on without inspecting
    prose agent messages."""

    conversation_id: UUID
    turn_index: int
    event_type: EventType
    slot_name: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
