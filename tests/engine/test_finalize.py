from __future__ import annotations

from engine.events import EventType
from engine.exceptions import LLMFailure
from engine.finalize import FinalizationEngine
from engine.schema import FinalSynthesis
from engine.state import Message, SlotState, SlotStatus
from llm_providers.fake_provider import ScriptedFakeLLMProvider

TRANSCRIPT = [Message(role="agent", content="hi"), Message(role="user", content="yes")]


def _filled_state(new_state, workflow):
    state = new_state.model_copy(deep=True)
    state.slots["confirmed"] = SlotState(name="confirmed", status=SlotStatus.FILLED, value=True)
    state.slots["detail"] = SlotState(name="detail", status=SlotStatus.FILLED, value="a detail")
    return state


async def test_synthesis_is_merged_into_structured_output(toy_workflow, new_state):
    fake = ScriptedFakeLLMProvider(
        final_synthesis=FinalSynthesis(conversation_summary="All good.", sentiment="positive")
    )
    result = await FinalizationEngine(llm=fake).finalize(
        _filled_state(new_state, toy_workflow), toy_workflow, TRANSCRIPT
    )

    assert result.synthesis_failed is False
    assert result.events == []
    assert result.output["conversation_summary"] == "All good."
    assert result.output["sentiment"] == "positive"
    assert result.output["confirmed"] is True


async def test_llm_failure_during_synthesis_still_produces_structured_output(toy_workflow, new_state):
    """The regression this exists for: the conversation is already marked
    complete and saved by the time finalization runs, so raising here left it
    permanently stranded — complete, no structured output, and no retry path
    because the views refuse to re-run a completed conversation."""
    fake = ScriptedFakeLLMProvider(final_synthesis=LLMFailure("model exploded"))

    result = await FinalizationEngine(llm=fake).finalize(
        _filled_state(new_state, toy_workflow), toy_workflow, TRANSCRIPT
    )

    assert result.synthesis_failed is True
    # The half HR actually needs — validated slot values — survives intact.
    assert result.output["confirmed"] is True
    assert result.output["detail"] == "a detail"
    # Only the prose degrades, and empty summary is the durable "re-runnable" marker.
    assert result.output["conversation_summary"] == ""
    assert result.output["sentiment"] == "neutral"


async def test_synthesis_failure_is_recorded_as_an_event(toy_workflow, new_state):
    fake = ScriptedFakeLLMProvider(final_synthesis=LLMFailure("model exploded"))

    result = await FinalizationEngine(llm=fake).finalize(
        _filled_state(new_state, toy_workflow), toy_workflow, TRANSCRIPT
    )

    assert [e.event_type for e in result.events] == [EventType.FINAL_SYNTHESIS_FAILED]
    assert "model exploded" in result.events[0].detail["error"]
