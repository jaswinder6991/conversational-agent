from __future__ import annotations

import pytest
from asgiref.sync import async_to_sync
from django.db.utils import IntegrityError

from engine.persistence import ConcurrentModificationError
from engine.state import ConversationState, Message
from persistence_django.models import Conversation, ConversationMessage
from persistence_django.store import DjangoPersistenceStore

pytestmark = pytest.mark.django_db


def test_double_submit_at_the_same_turn_index_is_rejected():
    """Two requests both load turn_index=1 and both independently advance to
    turn_index=2 — this is what a double-clicked 'Send' produces. Only the
    first write may land; the second must be rejected, not silently applied
    twice or allowed to clobber the first."""
    store = DjangoPersistenceStore()
    base = ConversationState(workflow_name="employee_return_v1", turn_index=1)
    Conversation.objects.create(id=base.conversation_id, workflow_name=base.workflow_name, turn_index=1)

    copy_a = base.model_copy(update={"turn_index": 2})
    copy_b = base.model_copy(update={"turn_index": 2})

    async_to_sync(store.save_turn)(copy_a, [], events=[])
    with pytest.raises(ConcurrentModificationError):
        async_to_sync(store.save_turn)(copy_b, [], events=[])

    row = Conversation.objects.get(id=base.conversation_id)
    assert row.turn_index == 2
    assert row.messages.count() == 0


def test_stale_turn_index_is_rejected():
    store = DjangoPersistenceStore()
    base = ConversationState(workflow_name="employee_return_v1", turn_index=3)
    Conversation.objects.create(id=base.conversation_id, workflow_name=base.workflow_name, turn_index=3)

    stale = base.model_copy(update={"turn_index": 2})
    with pytest.raises(ConcurrentModificationError):
        async_to_sync(store.save_turn)(stale, [], events=[])


def test_duplicate_message_for_the_same_turn_and_role_is_rejected_by_the_database():
    """The store's turn_index guard normally prevents this, so the constraint
    is defence in depth — but it is the only check the database itself
    enforces, and a future writer that bypasses DjangoPersistenceStore must
    still not be able to duplicate a turn's messages."""
    conversation = Conversation.objects.create(workflow_name="employee_return_v1", turn_index=1)
    ConversationMessage.objects.create(
        conversation=conversation, turn_index=1, role="user", content="yes"
    )
    # Same role, same turn: a replay. A different role at the same turn is the
    # normal case and must still be allowed.
    ConversationMessage.objects.create(
        conversation=conversation, turn_index=1, role="agent", content="thanks"
    )

    with pytest.raises(IntegrityError):
        ConversationMessage.objects.create(
            conversation=conversation, turn_index=1, role="user", content="yes again"
        )


def test_a_normal_two_message_turn_satisfies_the_constraint():
    """Guards the constraint itself: it must not reject the shape every real
    turn writes — one user message and one agent reply at the same index."""
    store = DjangoPersistenceStore()
    state = ConversationState(workflow_name="employee_return_v1", turn_index=1)
    async_to_sync(store.save_turn)(
        state,
        [Message(role="user", content="yes"), Message(role="agent", content="thanks")],
        events=[],
    )
    assert Conversation.objects.get(id=state.conversation_id).messages.count() == 2
