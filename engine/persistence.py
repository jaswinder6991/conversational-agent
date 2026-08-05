from __future__ import annotations

from typing import Protocol
from uuid import UUID

from engine.events import ConversationEvent
from engine.schema import FinalSynthesis
from engine.state import ConversationState, Message


class ConcurrentModificationError(Exception):
    """Raised when a save targets a turn_index the store has already moved past
    — a stale or double-submitted turn. Callers should reload and re-render
    current state rather than treating this as a hard failure."""


class PersistenceStore(Protocol):
    """Responsible only for storage (constitution: separation of
    responsibilities). Deliberately narrow — just enough for the engine to run
    with zero DB via the in-memory implementation below.

    Async for the same reason LLMProvider is: a live voice pipeline drives the
    engine from inside an event loop, and Django refuses synchronous ORM calls
    made from one (SynchronousOnlyOperation). Keeping the seam async means the
    thread-hopping lives inside the Django adapter, where it belongs, instead
    of leaking into the engine."""

    async def load_state(self, conversation_id: UUID) -> ConversationState: ...

    async def load_transcript(self, conversation_id: UUID) -> list[Message]: ...

    async def save_turn(
        self,
        state: ConversationState,
        new_messages: list[Message],
        events: list[ConversationEvent],
    ) -> None: ...

    async def append_final_synthesis(
        self,
        conversation_id: UUID,
        output: dict,
        synthesis: FinalSynthesis,
    ) -> None: ...


class InMemoryPersistenceStore:
    """Test double — no Django import anywhere in engine/. Single-process,
    dict-backed. Also usable to drive a CLI adapter without a database."""

    def __init__(self) -> None:
        self._states: dict[UUID, ConversationState] = {}
        self._transcripts: dict[UUID, list[Message]] = {}
        self._events: dict[UUID, list[ConversationEvent]] = {}
        self._final_outputs: dict[UUID, dict] = {}
        self._syntheses: dict[UUID, FinalSynthesis] = {}

    def seed(self, state: ConversationState, transcript: list[Message] | None = None) -> None:
        self._states[state.conversation_id] = state
        self._transcripts[state.conversation_id] = list(transcript or [])
        self._events.setdefault(state.conversation_id, [])

    async def load_state(self, conversation_id: UUID) -> ConversationState:
        return self._states[conversation_id].model_copy(deep=True)

    async def load_transcript(self, conversation_id: UUID) -> list[Message]:
        return list(self._transcripts.get(conversation_id, []))

    async def save_turn(
        self,
        state: ConversationState,
        new_messages: list[Message],
        events: list[ConversationEvent],
    ) -> None:
        current = self._states.get(state.conversation_id)
        # Strictly-greater, not just not-lesser: two concurrent callers that both
        # loaded turn_index=N and both advanced to N+1 must not both succeed —
        # only the first write may land, the second must see this as stale.
        if current is not None and state.turn_index <= current.turn_index:
            raise ConcurrentModificationError(
                f"stale or duplicate turn_index {state.turn_index} <= {current.turn_index}"
            )
        self._states[state.conversation_id] = state
        self._transcripts.setdefault(state.conversation_id, []).extend(new_messages)
        self._events.setdefault(state.conversation_id, []).extend(events)

    async def append_final_synthesis(
        self,
        conversation_id: UUID,
        output: dict,
        synthesis: FinalSynthesis,
    ) -> None:
        self._final_outputs[conversation_id] = output
        self._syntheses[conversation_id] = synthesis

    def events_for(self, conversation_id: UUID) -> list[ConversationEvent]:
        return list(self._events.get(conversation_id, []))

    def final_output_for(self, conversation_id: UUID) -> dict | None:
        return self._final_outputs.get(conversation_id)
