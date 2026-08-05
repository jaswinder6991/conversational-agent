from __future__ import annotations

import pytest

from engine.conversation import ConversationRunner
from engine.events import EventType
from engine.exceptions import LLMFailure
from engine.persistence import ConcurrentModificationError, InMemoryPersistenceStore
from engine.registry import WorkflowRegistry
from engine.schema import FinalSynthesis, SlotExtraction
from engine.state import Message
from llm_providers.fake_provider import ScriptedFakeLLMProvider, TurnScript


@pytest.fixture
def workflows(toy_workflow) -> WorkflowRegistry:
    registry = WorkflowRegistry()
    registry.register(toy_workflow)
    return registry


@pytest.fixture
def seeded_store(new_state) -> InMemoryPersistenceStore:
    store = InMemoryPersistenceStore()
    store.seed(new_state, transcript=[Message(role="agent", content="Hello there")])
    return store


def _completing_script() -> list[TurnScript]:
    """Two turns: `detail` only becomes relevant once `confirmed` is True, so
    it cannot be filled in the same turn that opens it."""
    return [
        TurnScript(agent_message="Great — what detail?", extractions=[SlotExtraction(slot_name="confirmed", value=True, resolution="answered")]),
        TurnScript(agent_message="Thanks!", extractions=[
                SlotExtraction(slot_name="detail", value="a detail", resolution="answered")
            ]),
    ]


async def _advance_to_completion(runner, conversation_id):
    await runner.advance(conversation_id, "yes")
    return await runner.advance(conversation_id, "a detail")


async def test_advance_persists_turn_and_final_output(seeded_store, workflows, new_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=_completing_script(),
        final_synthesis=FinalSynthesis(conversation_summary="Done.", sentiment="positive"),
    )
    runner = ConversationRunner(store=seeded_store, llm=fake, workflows=workflows)

    outcome = await _advance_to_completion(runner, new_state.conversation_id)

    assert outcome.is_complete is True
    stored = seeded_store.final_output_for(new_state.conversation_id)
    assert stored["conversation_summary"] == "Done."
    assert stored["confirmed"] is True
    # Both the user message and the agent reply were appended.
    assert [m.content for m in await seeded_store.load_transcript(new_state.conversation_id)][-2:] == [
        "a detail",
        "Thanks!",
    ]


async def test_finalization_events_land_in_the_same_save_as_the_turn(seeded_store, workflows, new_state):
    """append_final_synthesis takes no events, so finalization must run before
    save_turn or its events are silently dropped."""
    fake = ScriptedFakeLLMProvider(
        turn_script=_completing_script(), final_synthesis=LLMFailure("synthesis down")
    )
    runner = ConversationRunner(store=seeded_store, llm=fake, workflows=workflows)

    await _advance_to_completion(runner, new_state.conversation_id)

    event_types = [e.event_type for e in seeded_store.events_for(new_state.conversation_id)]
    assert EventType.FINAL_SYNTHESIS_FAILED in event_types
    assert EventType.CONVERSATION_COMPLETED in event_types


async def test_synthesis_failure_does_not_prevent_structured_output_being_stored(
    seeded_store, workflows, new_state
):
    fake = ScriptedFakeLLMProvider(
        turn_script=_completing_script(), final_synthesis=LLMFailure("synthesis down")
    )
    runner = ConversationRunner(store=seeded_store, llm=fake, workflows=workflows)

    await _advance_to_completion(runner, new_state.conversation_id)

    stored = seeded_store.final_output_for(new_state.conversation_id)
    assert stored is not None
    assert stored["confirmed"] is True
    assert stored["conversation_summary"] == ""


class RaceLosingStore(InMemoryPersistenceStore):
    """Simulates another caller landing the same turn in the window between
    this runner's load_state and its save_turn."""

    async def save_turn(self, state, new_messages, events):
        self._states[state.conversation_id].turn_index = state.turn_index
        return await super().save_turn(state, new_messages, events)


async def test_losing_the_concurrency_race_writes_no_final_output(workflows, new_state):
    """append_final_synthesis must run after save_turn: a caller that loses the
    race should write nothing at all, not a final output for a turn that was
    rejected."""
    store = RaceLosingStore()
    store.seed(new_state, transcript=[Message(role="agent", content="Hello there")])
    fake = ScriptedFakeLLMProvider(
        turn_script=_completing_script(),
        final_synthesis=FinalSynthesis(conversation_summary="Done.", sentiment="positive"),
    )
    runner = ConversationRunner(store=store, llm=fake, workflows=workflows)

    with pytest.raises(ConcurrentModificationError):
        await runner.advance(new_state.conversation_id, "yes, a detail")

    assert store.final_output_for(new_state.conversation_id) is None
