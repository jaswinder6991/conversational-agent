from __future__ import annotations

from uuid import UUID

from asgiref.sync import sync_to_async
from django.db import transaction
from django.utils import timezone

from engine.events import ConversationEvent
from engine.persistence import ConcurrentModificationError
from engine.schema import FinalSynthesis
from engine.state import ConversationState, Message, SlotState
from persistence_django.db import releasing
from persistence_django.models import Conversation
from persistence_django.models import ConversationEvent as ConversationEventModel
from persistence_django.models import ConversationMessage


class DjangoPersistenceStore:
    """The only place ConversationState is converted to/from Django rows.
    Every public method is async (see PersistenceStore): Django's ORM refuses
    to run synchronously inside an event loop, and a live voice pipeline drives
    the engine from one. The sync bodies below are the real implementations;
    the async wrappers hop them onto a worker thread. thread_sensitive=True
    keeps them on a single shared thread so `transaction.atomic` and
    `select_for_update` still see one consistent connection.

    Concurrency: save_turn takes the row lock via select_for_update(), then
    rejects (raises ConcurrentModificationError) a write whose turn_index does
    not strictly advance past what's already stored — this is what makes a
    double-submitted HTTP turn safe with no sticky session. Callers must not
    invoke this for a conversation already marked complete (the chat/voice
    views enforce that before running the engine at all)."""

    async def load_state(self, conversation_id: UUID) -> ConversationState:
        return await sync_to_async(self._load_state, thread_sensitive=True)(conversation_id)

    @releasing
    def _load_state(self, conversation_id: UUID) -> ConversationState:
        row = Conversation.objects.get(id=conversation_id)
        return _state_from_row(row)

    async def load_transcript(self, conversation_id: UUID) -> list[Message]:
        return await sync_to_async(self._load_transcript, thread_sensitive=True)(conversation_id)

    # The release that matters most: this is the last database call before the
    # turn's two LLM calls, so without it the connection opened here is held
    # for their whole duration.
    @releasing
    def _load_transcript(self, conversation_id: UUID) -> list[Message]:
        rows = Conversation.objects.get(id=conversation_id).messages.order_by("created_at", "id")
        return [Message(role=row.role, content=row.content, created_at=row.created_at) for row in rows]

    async def save_turn(
        self,
        state: ConversationState,
        new_messages: list[Message],
        events: list[ConversationEvent],
    ) -> None:
        await sync_to_async(self._save_turn, thread_sensitive=True)(state, new_messages, events)

    # Outside `atomic`, so the transaction has committed before the connection
    # is released — see persistence_django/db.py.
    @releasing
    @transaction.atomic
    def _save_turn(
        self,
        state: ConversationState,
        new_messages: list[Message],
        events: list[ConversationEvent],
    ) -> None:
        row, created = Conversation.objects.select_for_update().get_or_create(
            id=state.conversation_id,
            defaults={
                "workflow_name": state.workflow_name,
                "turn_index": state.turn_index,
                "slots": _slots_to_json(state),
                "context": state.context,
                "is_complete": state.is_complete,
                "turns_without_progress": state.turns_without_progress,
            },
        )
        if not created:
            if state.turn_index <= row.turn_index:
                raise ConcurrentModificationError(
                    f"stale or duplicate turn_index {state.turn_index} <= {row.turn_index} "
                    f"for conversation {state.conversation_id}"
                )
            row.turn_index = state.turn_index
            row.slots = _slots_to_json(state)
            row.context = state.context
            row.is_complete = state.is_complete
            row.turns_without_progress = state.turns_without_progress
            row.save(update_fields=[
                "turn_index", "slots", "context", "is_complete",
                "turns_without_progress", "updated_at",
            ])

        if new_messages:
            ConversationMessage.objects.bulk_create(
                ConversationMessage(conversation=row, turn_index=state.turn_index, role=m.role, content=m.content)
                for m in new_messages
            )
        if events:
            ConversationEventModel.objects.bulk_create(
                ConversationEventModel(
                    conversation=row,
                    turn_index=e.turn_index,
                    event_type=e.event_type.value,
                    slot_name=e.slot_name,
                    detail=e.detail,
                )
                for e in events
            )

    async def append_final_synthesis(
        self, conversation_id: UUID, output: dict, synthesis: FinalSynthesis
    ) -> None:
        await sync_to_async(self._append_final_synthesis, thread_sensitive=True)(
            conversation_id, output, synthesis
        )

    @releasing
    def _append_final_synthesis(
        self, conversation_id: UUID, output: dict, synthesis: FinalSynthesis
    ) -> None:
        Conversation.objects.filter(id=conversation_id).update(
            structured_output=output,
            conversation_summary=synthesis.conversation_summary,
            sentiment=synthesis.sentiment,
            completed_at=timezone.now(),
        )

    async def create_conversation(self, state: ConversationState, opening_message: Message) -> None:
        """Explicit creation path for the very first turn (the greeting) —
        avoids a `created` conversation ever existing with zero messages."""
        await self.save_turn(state, [opening_message], events=[])


def _slots_to_json(state: ConversationState) -> dict:
    return {name: slot.model_dump(mode="json") for name, slot in state.slots.items()}


def _state_from_row(row: Conversation) -> ConversationState:
    slots = {name: SlotState.model_validate(value) for name, value in row.slots.items()}
    return ConversationState(
        conversation_id=row.id,
        workflow_name=row.workflow_name,
        turn_index=row.turn_index,
        slots=slots,
        is_complete=row.is_complete,
        context=row.context,
        turns_without_progress=row.turns_without_progress,
    )
