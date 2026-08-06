"""A rejected value has to come back as an explanation, not just as a re-ask.

Validation and this file are one feature. Without the feedback path, a slot
whose value fails validation renders in the next prompt exactly like a slot
nobody has asked about yet — so the agent asks the same question in the same
words, gets the same answer, and the slot is `DEFERRED` after three rounds of a
loop it cannot win. Richer validators make that loop *more* likely, not less,
which is why they could not ship without this.

The last test in this file is the one that matters. Everything above it checks
engine state; that one checks what the model was actually handed, and a
scripted fake will happily return a correct-looking answer to a prompt that
never mentioned the problem.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from engine.events import EventType
from engine.exceptions import ValidationFailure
from engine.schema import SlotExtraction
from engine.state import ConversationState, Message, SlotStatus
from engine.turn import TurnEngine
from engine.workflow import SlotDefinition, WorkflowDefinition
from llm_providers.fake_provider import ScriptedFakeLLMProvider, TurnScript


class _Output(BaseModel):
    conversation_summary: str = ""
    sentiment: str = "neutral"


def _small_number(value):
    number = int(value)
    if number > 10:
        raise ValidationFailure(f"{number} is more than this question allows")
    return number


@pytest.fixture
def workflow() -> WorkflowDefinition:
    return WorkflowDefinition(
        name="validating_toy",
        objective="test workflow",
        slots=[
            SlotDefinition(name="count", description="how many?", validate_value=_small_number),
            SlotDefinition(
                name="secret",
                description="the code",
                validate_value=str,
                readback=True,
            ),
        ],
        opening_messages={"en": "Hello"},
        build_output=lambda state: _Output(),
    )


@pytest.fixture
def state(workflow) -> ConversationState:
    return ConversationState(workflow_name=workflow.name)


def _said(text: str) -> list[Message]:
    return [Message(role="agent", content="how many?"), Message(role="user", content=text)]


def _answer(name, value):
    return SlotExtraction(slot_name=name, value=value, resolution="answered")


async def test_a_rejected_value_leaves_the_slot_open_with_the_reason_attached(workflow, state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[TurnScript(agent_message="ok", extractions=[_answer("count", 99)])]
    )
    outcome = await TurnEngine(llm=fake).handle_turn(state, workflow, _said("ninety nine"))

    slot = outcome.new_state.slots["count"]
    assert slot.status == SlotStatus.NEEDS_CLARIFICATION
    assert slot.value is None
    assert "more than this question allows" in slot.last_error


async def test_the_event_log_records_what_was_rejected_and_why(workflow, state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[TurnScript(agent_message="ok", extractions=[_answer("count", 99)])]
    )
    outcome = await TurnEngine(llm=fake).handle_turn(state, workflow, _said("ninety nine"))

    event = next(
        e for e in outcome.events if e.event_type == EventType.SLOT_NEEDS_CLARIFICATION
    )
    assert event.detail["reason"] == "validation_failed"
    assert event.detail["rejected_value"] == 99
    assert "more than this question allows" in event.detail["error"]


async def test_a_value_that_eventually_lands_clears_the_complaint(workflow, state):
    """A slot that filled must stop reporting how it got there, or the next
    prompt asks the model to explain a problem that no longer exists."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="ok", extractions=[_answer("count", 99)]),
            TurnScript(agent_message="ok", extractions=[_answer("count", 3)]),
        ]
    )
    engine = TurnEngine(llm=fake)
    first = await engine.handle_turn(state, workflow, _said("ninety nine"))
    second = await engine.handle_turn(first.new_state, workflow, _said("three"))

    slot = second.new_state.slots["count"]
    assert slot.status == SlotStatus.FILLED
    assert slot.last_error is None


async def test_the_raw_value_is_kept_when_normalising_changed_it(workflow, state):
    """Once validators normalise, the transcript and the record diverge. The
    event log is the only place the two ever meet, so it carries both."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[TurnScript(agent_message="ok", extractions=[_answer("count", "7")])]
    )
    outcome = await TurnEngine(llm=fake).handle_turn(state, workflow, _said("seven"))

    event = next(e for e in outcome.events if e.event_type == EventType.SLOT_FILLED)
    assert event.detail["value"] == 7
    assert event.detail["raw"] == "7"


async def test_the_reason_reaches_the_model_on_the_next_turn(workflow, state):
    """The test this whole file is for.

    Engine state being right is not the point — the point is that the *model*
    is told. A scripted fake returns what it was scripted with regardless of
    what it was asked, so the only way to check is to look at what it was
    handed, which is exactly the blind spot that let a slot be re-asked
    identically three times behind a green suite."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="ok", extractions=[_answer("count", 99)]),
            TurnScript(agent_message="ok", extractions=[]),
        ]
    )
    engine = TurnEngine(llm=fake)
    first = await engine.handle_turn(state, workflow, _said("ninety nine"))
    await engine.handle_turn(first.new_state, workflow, _said("ninety nine again"))

    # Both halves of the second turn, not just the reply: the extraction call
    # needs it too, or the model re-sends the value that was just thrown away.
    second_turn_calls = fake.calls[2:]
    assert len(second_turn_calls) == 2
    for call in second_turn_calls:
        assert "more than this question allows" in call["clarifications"]["count"]


def test_the_prompt_renders_the_reason_as_something_the_agent_can_say(workflow):
    from llm_providers.prompts import build_reply_system_prompt

    prompt = build_reply_system_prompt(
        workflow,
        workflow.slots,
        clarifications={"count": "99 is more than this question allows"},
    )
    assert "99 is more than this question allows" in prompt
    assert "say briefly what the problem was" in prompt


def test_a_slot_with_no_complaint_renders_unchanged(workflow):
    from llm_providers.prompts import build_reply_system_prompt

    prompt = build_reply_system_prompt(workflow, workflow.slots, clarifications={})
    assert "did not stick" not in prompt


def test_a_readback_slot_asks_the_agent_to_confirm_the_value(workflow):
    """Validation can prove a phone number has the right shape and nothing
    more. Two transposed digits pass every check there is."""
    from llm_providers.prompts import build_reply_system_prompt

    prompt = build_reply_system_prompt(workflow, workflow.slots)
    assert "secret" in prompt
    assert "repeat it back" in prompt


def test_no_readback_instruction_when_no_slot_asks_for_one(workflow):
    from llm_providers.prompts import build_reply_system_prompt

    no_readback = [slot for slot in workflow.slots if not slot.readback]
    prompt = build_reply_system_prompt(workflow, no_readback)
    assert "repeat it back" not in prompt


# --- Readback needs a turn of its own --------------------------------------------


async def test_a_readback_slot_does_not_end_the_call_on_the_turn_it_fills(workflow, state):
    """Otherwise the agent asks "is that correct?" and hangs up.

    The readback slot is usually the last one asked, so the turn that records
    it is also the turn every slot becomes filled — and `_complete` uses the
    agent's message as the closing line. A prompt instruction with no state
    behind it makes that the likely path, not a rare one."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(
                agent_message="Let me read that back — is that right?",
                extractions=[_answer("count", 3), _answer("secret", "abc")],
            ),
            TurnScript(agent_message="Perfect, thanks — that's everything.", extractions=[]),
        ]
    )
    engine = TurnEngine(llm=fake)

    first = await engine.handle_turn(state, workflow, _said("three, abc"))
    assert first.new_state.slots["secret"].status == SlotStatus.FILLED
    assert first.new_state.slots["secret"].confirmed is False
    assert first.is_complete is False

    second = await engine.handle_turn(first.new_state, workflow, _said("yes that's right"))
    assert second.new_state.slots["secret"].confirmed is True
    assert second.is_complete is True
    assert second.agent_message == "Perfect, thanks — that's everything."


async def test_the_confirmation_turn_tells_the_model_what_to_read_back(workflow, state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="ok", extractions=[_answer("count", 3), _answer("secret", "abc")]),
            TurnScript(agent_message="ok", extractions=[]),
        ]
    )
    engine = TurnEngine(llm=fake)
    first = await engine.handle_turn(state, workflow, _said("three, abc"))
    await engine.handle_turn(first.new_state, workflow, _said("yes"))

    for call in fake.calls[2:]:
        assert call["pending_confirmation"] == {"secret": "abc"}
        # The slot is FILLED, so it is only in open_slots because the
        # confirmation put it there — the prompt needs something to talk about.
        assert "secret" in call["open_slots"]


async def test_correcting_a_read_back_value_asks_for_confirmation_again(workflow, state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="ok", extractions=[_answer("count", 3), _answer("secret", "abc")]),
            TurnScript(agent_message="ok", extractions=[_answer("secret", "abd")]),
            TurnScript(agent_message="ok", extractions=[]),
        ]
    )
    engine = TurnEngine(llm=fake)
    first = await engine.handle_turn(state, workflow, _said("three, abc"))
    second = await engine.handle_turn(first.new_state, workflow, _said("no, abd"))

    assert second.new_state.slots["secret"].confirmed is False
    assert second.is_complete is False

    third = await engine.handle_turn(second.new_state, workflow, _said("yes"))
    assert third.is_complete is True


async def test_re_reporting_the_same_value_does_not_keep_the_call_alive(workflow, state):
    """A model that echoes an unchanged value every turn would otherwise hold
    the conversation open forever."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="ok", extractions=[_answer("count", 3), _answer("secret", "abc")]),
            TurnScript(agent_message="ok", extractions=[_answer("secret", "abc")]),
        ]
    )
    engine = TurnEngine(llm=fake)
    first = await engine.handle_turn(state, workflow, _said("three, abc"))
    second = await engine.handle_turn(first.new_state, workflow, _said("yes, abc"))

    assert second.new_state.slots["secret"].confirmed is True
    assert second.is_complete is True
