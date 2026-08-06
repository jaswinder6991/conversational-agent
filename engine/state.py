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

    turns_open: int = 0
    """How many turns this slot has been put in front of the model unanswered.

    Distinct from `attempts`, which counts times an answer was *tried* and did
    not stick. A slot nobody ever asks about never gets an attempt, so without
    this it sits at zero forever and the conversation can never finish — which
    is exactly how a check-in ends with the agent saying goodbye while the
    engine still considers it open. Counting exposure rather than failure is
    what lets the engine give up on a question that is simply never reached."""

    last_error: str | None = None
    """Why the most recent attempt at this slot didn't land, in words that can
    be said out loud — it is fed into the next turn's prompt (see
    `prompts._open_slots_block`) so the agent explains the problem instead of
    re-asking the same question verbatim. Cleared when the slot fills."""

    confirmed: bool = True
    """Whether the agent has read this value back and been told it is right.

    Only meaningful on a slot with `SlotDefinition.readback`; every other slot
    stays trivially confirmed. Filling a readback slot with a new value clears
    it, and a conversation with an unconfirmed value is not finished no matter
    how few slots are open — without a state flag behind it, the readback is
    just a prompt instruction, and the model can perform it on the same turn
    the conversation ends ("is that correct?", hang up).

    It lives here rather than on `ConversationState` because `SlotState` is
    serialised into the `slots` JSONB column and so round-trips for free."""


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

    turns_without_progress: int = 0
    """Consecutive turns that recorded nothing new.

    The stall signal. A slot waiting its turn in a long workflow looks exactly
    like a slot nobody will ever answer if you only count how long it has been
    open — the difference is whether the conversation is still moving. While
    answers keep landing, an outstanding question is simply queued; once several
    turns pass and nothing lands at all, the agent is asking something the
    employee is not going to answer, and pressing further just repeats the
    question until they hang up."""

    def open_slot_names(self) -> list[str]:
        """Slots that still need an answer: freshly OPEN or awaiting clarification."""
        return [
            name
            for name, slot in self.slots.items()
            if slot.status in (SlotStatus.OPEN, SlotStatus.NEEDS_CLARIFICATION)
        ]
