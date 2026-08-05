from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class SlotStatus(str, Enum):
    OPEN = "open"
    FILLED = "filled"
    NEEDS_CLARIFICATION = "needs_clarification"
    DEFERRED = "deferred"
    REFUSED = "refused"
    NOT_APPLICABLE = "not_applicable"


class SlotState(BaseModel):
    name: str
    status: SlotStatus = SlotStatus.OPEN
    value: Any | None = None
    attempts: int = 0


class Message(BaseModel):
    role: Literal["agent", "user", "system"]
    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ConversationState(BaseModel):
    conversation_id: UUID = Field(default_factory=uuid4)
    workflow_name: str
    turn_index: int = 0
    slots: dict[str, SlotState] = Field(default_factory=dict)
    is_complete: bool = False
    context: dict[str, Any] = Field(default_factory=dict)

    def open_slot_names(self) -> list[str]:
        """Slots that still need an answer: freshly OPEN or awaiting clarification."""
        return [
            name
            for name, slot in self.slots.items()
            if slot.status in (SlotStatus.OPEN, SlotStatus.NEEDS_CLARIFICATION)
        ]
