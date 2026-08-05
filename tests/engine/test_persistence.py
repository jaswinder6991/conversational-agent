from __future__ import annotations

import pytest

from engine.persistence import ConcurrentModificationError, InMemoryPersistenceStore
from engine.state import ConversationState, Message


def _state(turn_index: int, conversation_id=None) -> ConversationState:
    kwargs = {"workflow_name": "toy", "turn_index": turn_index}
    if conversation_id is not None:
        kwargs["conversation_id"] = conversation_id
    return ConversationState(**kwargs)


async def test_round_trip_state_and_transcript():
    store = InMemoryPersistenceStore()
    state = _state(0)
    store.seed(state, transcript=[Message(role="agent", content="hi")])

    loaded = await store.load_state(state.conversation_id)
    assert loaded.turn_index == 0
    assert (await store.load_transcript(state.conversation_id))[0].content == "hi"


async def test_save_turn_persists_new_state_messages_and_events():
    store = InMemoryPersistenceStore()
    state = _state(0)
    store.seed(state)

    advanced = state.model_copy(update={"turn_index": 1})
    await store.save_turn(advanced, [Message(role="user", content="hello")], events=[])

    assert (await store.load_state(state.conversation_id)).turn_index == 1
    assert (await store.load_transcript(state.conversation_id))[0].content == "hello"


async def test_double_submit_at_the_same_turn_index_is_rejected():
    """Simulates two concurrent requests that both loaded turn_index=1 and both
    independently advanced to turn_index=2 — only the first write may win."""
    store = InMemoryPersistenceStore()
    base = _state(1)
    store.seed(base)

    copy_a = base.model_copy(update={"turn_index": 2})
    copy_b = base.model_copy(update={"turn_index": 2})

    await store.save_turn(copy_a, [], events=[])
    with pytest.raises(ConcurrentModificationError):
        await store.save_turn(copy_b, [], events=[])


async def test_strictly_older_turn_index_is_also_rejected():
    store = InMemoryPersistenceStore()
    base = _state(3)
    store.seed(base)

    stale = base.model_copy(update={"turn_index": 2})
    with pytest.raises(ConcurrentModificationError):
        await store.save_turn(stale, [], events=[])
