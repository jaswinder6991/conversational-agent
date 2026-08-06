from __future__ import annotations

from datetime import date

import pytest
from asgiref.sync import async_to_sync

from engine.events import ConversationEvent, EventType
from engine.schema import FinalSynthesis
from engine.state import ConversationState, Message, SlotState, SlotStatus
from persistence_django.models import Conversation
from persistence_django.store import DjangoPersistenceStore

pytestmark = pytest.mark.django_db


def _fresh_state() -> ConversationState:
    return ConversationState(
        workflow_name="employee_return_v1",
        context={"employee_name": "David"},
        slots={"return_date": SlotState(name="return_date")},
    )


def test_create_conversation_persists_state_and_opening_message():
    store = DjangoPersistenceStore()
    state = _fresh_state()

    async_to_sync(store.create_conversation)(state, Message(role="agent", content="Hi David!"))

    row = Conversation.objects.get(id=state.conversation_id)
    assert row.workflow_name == "employee_return_v1"
    assert row.messages.count() == 1
    assert row.messages.first().content == "Hi David!"

    loaded = async_to_sync(store.load_state)(state.conversation_id)
    assert loaded.workflow_name == "employee_return_v1"
    assert loaded.turn_index == 0


def test_save_turn_round_trips_slot_state_including_dates():
    store = DjangoPersistenceStore()
    state = _fresh_state()
    async_to_sync(store.create_conversation)(state, Message(role="agent", content="Hi"))

    advanced = async_to_sync(store.load_state)(state.conversation_id)
    advanced.turn_index = 1
    advanced.slots["return_date"] = SlotState(name="return_date", status=SlotStatus.FILLED, value=date(2026, 8, 21))

    event = ConversationEvent(
        conversation_id=state.conversation_id,
        turn_index=1,
        event_type=EventType.SLOT_FILLED,
        slot_name="return_date",
    )
    async_to_sync(store.save_turn)(advanced, [Message(role="user", content="Aug 21")], events=[event])

    reloaded = async_to_sync(store.load_state)(state.conversation_id)
    assert reloaded.turn_index == 1
    assert reloaded.slots["return_date"].status == SlotStatus.FILLED
    # dates round-trip through JSON as ISO strings inside SlotState.value; the
    # workflow's own validate_value is what produces a `date` object in the
    # first place, storage just needs to preserve the JSON-safe form faithfully.
    assert reloaded.slots["return_date"].value in (date(2026, 8, 21), "2026-08-21")

    row = Conversation.objects.get(id=state.conversation_id)
    assert row.messages.count() == 2
    assert row.events.count() == 1


def test_append_final_synthesis_stores_structured_output():
    store = DjangoPersistenceStore()
    state = _fresh_state()
    async_to_sync(store.create_conversation)(state, Message(role="agent", content="Hi"))

    output = {"employee_name": "David", "return_status": "scheduled"}
    synthesis = FinalSynthesis(conversation_summary="All good.", sentiment="positive")
    async_to_sync(store.append_final_synthesis)(state.conversation_id, output, synthesis)

    row = Conversation.objects.get(id=state.conversation_id)
    assert row.structured_output == output
    assert row.conversation_summary == "All good."
    assert row.sentiment == "positive"
    assert row.completed_at is not None


def test_an_unconfirmed_readback_survives_a_round_trip():
    """The failure this exists for: the confirmation flag first lived on
    `ConversationState`, which the store does not serialise — so it was correct
    in memory, lost on save, and the conversation completed on the very turn
    the agent asked "is that correct?". `SlotState` goes into the `slots` JSONB
    column, which is why it lives there instead."""
    store = DjangoPersistenceStore()
    state = _fresh_state()
    state.slots["return_date"].confirmed = False
    state.slots["return_date"].last_error = "that date has already gone past"
    async_to_sync(store.create_conversation)(state, Message(role="agent", content="Hi David!"))

    loaded = async_to_sync(store.load_state)(state.conversation_id)
    assert loaded.slots["return_date"].confirmed is False
    assert loaded.slots["return_date"].last_error == "that date has already gone past"
