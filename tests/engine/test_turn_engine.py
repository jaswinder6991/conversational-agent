from __future__ import annotations

from pydantic import BaseModel

from engine.events import EventType
from engine.exceptions import LLMFailure
from engine.schema import SlotExtraction, SlotExtractions
from engine.state import ConversationState, Message, SlotStatus
from engine.turn import TurnEngine
from engine.workflow import SlotDefinition, WorkflowDefinition
from llm_providers.fake_provider import ScriptedFakeLLMProvider, TurnScript


def _msg(role, content):
    return Message(role=role, content=content)


class _Unused(BaseModel):
    """build_output is never called in these tests; the engine only needs the
    attribute to exist to construct a WorkflowDefinition."""


def _bool_only(value):
    if isinstance(value, bool):
        return value
    raise ValueError(f"expected bool, got {value!r}")


def test_start_renders_opening_message_with_context(toy_workflow, new_state):
    engine = TurnEngine(llm=ScriptedFakeLLMProvider())
    outcome = engine.start(new_state, toy_workflow)
    assert outcome.agent_message == "Hello there"
    assert outcome.is_complete is False


async def test_happy_path_fills_slots_and_completes(toy_workflow, new_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Great — what's the detail?", extractions=[SlotExtraction(slot_name="confirmed", value=True, resolution="answered")]),
            TurnScript(agent_message="Got it, thanks!", extractions=[SlotExtraction(slot_name="detail", value="avoid stairs", resolution="answered")]),
        ]
    )
    engine = TurnEngine(llm=fake)
    transcript = [_msg("agent", "Hello there")]

    outcome1 = await engine.handle_turn(new_state, toy_workflow, transcript + [_msg("user", "yes")])
    assert outcome1.new_state.slots["confirmed"].status == SlotStatus.FILLED
    assert outcome1.new_state.slots["confirmed"].value is True
    # 'detail' became relevant the moment 'confirmed' was filled, so it is open
    # for the next turn. The model said nothing about it here; had it done so,
    # the value would have landed in this same turn (see
    # test_a_slot_opened_by_this_turn_can_be_filled_by_this_turn).
    assert outcome1.new_state.slots["detail"].status == SlotStatus.OPEN
    assert outcome1.is_complete is False

    outcome2 = await engine.handle_turn(
        outcome1.new_state, toy_workflow, transcript + [_msg("user", "avoid stairs")]
    )
    assert outcome2.new_state.slots["detail"].status == SlotStatus.FILLED
    assert outcome2.new_state.slots["detail"].value == "avoid stairs"
    assert outcome2.is_complete is True
    assert any(e.event_type == EventType.CONVERSATION_COMPLETED for e in outcome2.events)


async def test_unresolved_answer_retries_then_defers(toy_workflow, new_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Sorry, could you say yes or no?", extractions=[SlotExtraction(slot_name="confirmed", value=None, resolution="unresolved")]),
            TurnScript(agent_message="No worries, we can follow up later.", extractions=[SlotExtraction(slot_name="confirmed", value=None, resolution="unresolved")]),
        ]
    )
    engine = TurnEngine(llm=fake, max_attempts_per_slot=2)
    transcript = [_msg("agent", "Hello there")]

    outcome1 = await engine.handle_turn(new_state, toy_workflow, transcript + [_msg("user", "hmm not sure")])
    assert outcome1.new_state.slots["confirmed"].status == SlotStatus.NEEDS_CLARIFICATION
    assert outcome1.new_state.slots["confirmed"].attempts == 1
    assert any(e.event_type == EventType.SLOT_NEEDS_CLARIFICATION for e in outcome1.events)
    assert outcome1.is_complete is False

    outcome2 = await engine.handle_turn(outcome1.new_state, toy_workflow, transcript + [_msg("user", "still unsure")])
    assert outcome2.new_state.slots["confirmed"].status == SlotStatus.DEFERRED
    assert any(e.event_type == EventType.SLOT_DEFERRED for e in outcome2.events)
    # 'detail' never becomes relevant since 'confirmed' never got a True value,
    # so the conversation has nothing left to ask and completes.
    assert outcome2.is_complete is True


async def test_refusal_is_immediate_no_retry(toy_workflow, new_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="That's okay, I won't ask again.", extractions=[SlotExtraction(slot_name="confirmed", value=None, resolution="refused")])
        ]
    )
    engine = TurnEngine(llm=fake, max_attempts_per_slot=3)
    transcript = [_msg("agent", "Hello there")]

    outcome = await engine.handle_turn(new_state, toy_workflow, transcript + [_msg("user", "I'd rather not say")])
    assert outcome.new_state.slots["confirmed"].status == SlotStatus.REFUSED
    assert outcome.new_state.slots["confirmed"].attempts == 0
    assert any(e.event_type == EventType.SLOT_REFUSED for e in outcome.events)
    assert outcome.is_complete is True


async def test_invalid_value_is_treated_as_unresolved(toy_workflow, new_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Hmm, could you clarify?", extractions=[SlotExtraction(slot_name="confirmed", value="banana", resolution="answered")])
        ]
    )
    engine = TurnEngine(llm=fake)
    transcript = [_msg("agent", "Hello there")]

    outcome = await engine.handle_turn(new_state, toy_workflow, transcript + [_msg("user", "banana")])
    assert outcome.new_state.slots["confirmed"].status == SlotStatus.NEEDS_CLARIFICATION
    assert outcome.new_state.slots["confirmed"].attempts == 1

    # A validation failure must be distinguishable in the event log from the
    # LLM genuinely saying "unresolved" — both used to log as an identical,
    # detail-less SLOT_NEEDS_CLARIFICATION event, which made a real bug (an
    # answer silently failing validation) indistinguishable from an ambiguous
    # answer when reading the event log after the fact.
    clarification_events = [e for e in outcome.events if e.event_type == EventType.SLOT_NEEDS_CLARIFICATION]
    assert clarification_events[0].detail["reason"] == "validation_failed"
    assert clarification_events[0].detail["rejected_value"] == "banana"


async def test_llm_failure_does_not_crash_and_state_is_unchanged(toy_workflow, new_state):
    fake = ScriptedFakeLLMProvider(turn_script=[TurnScript(reply_error=LLMFailure("upstream timeout"))])
    engine = TurnEngine(llm=fake)
    transcript = [_msg("agent", "Hello there")]

    outcome = await engine.handle_turn(new_state, toy_workflow, transcript + [_msg("user", "yes")])

    assert outcome.new_state.slots["confirmed"].status == SlotStatus.OPEN
    assert outcome.new_state.slots["confirmed"].attempts == 0
    assert outcome.is_complete is False
    event_types = [e.event_type for e in outcome.events]
    assert EventType.LLM_ERROR in event_types
    assert EventType.LLM_RETRY in event_types

    # Recovery: a normal scripted response on the next turn proceeds as usual.
    fake._turn_script.append(
        TurnScript(agent_message="Thanks!", extractions=[SlotExtraction(slot_name="confirmed", value=True, resolution="answered")])
    )
    recovered = await engine.handle_turn(outcome.new_state, toy_workflow, transcript + [_msg("user", "yes")])
    assert recovered.new_state.slots["confirmed"].status == SlotStatus.FILLED


async def test_extraction_for_a_permanently_closed_slot_is_ignored(toy_workflow, new_state):
    """`detail` is only relevant when `confirmed` is True. Answering False
    closes it for this conversation, so a value the model volunteers for it
    anyway must be dropped rather than stored against a question that will
    never be asked."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Understood.", extractions=[
                    SlotExtraction(slot_name="confirmed", value=False, resolution="answered"),
                    SlotExtraction(slot_name="detail", value="sneaky", resolution="answered"),
                ])
        ]
    )
    engine = TurnEngine(llm=fake)
    transcript = [_msg("agent", "Hello there")]

    outcome = await engine.handle_turn(new_state, toy_workflow, transcript + [_msg("user", "no")])
    assert outcome.new_state.slots["confirmed"].status == SlotStatus.FILLED
    assert outcome.new_state.slots["detail"].status == SlotStatus.NOT_APPLICABLE
    assert outcome.new_state.slots["detail"].value is None


async def test_a_slot_opened_by_this_turn_can_be_filled_by_this_turn(toy_workflow, new_state):
    """One utterance can answer a gating question and the question it gates —
    "yes, I can't stand for long periods" is both `accommodation_needed` and
    `accommodation_details`. `detail` is NOT_APPLICABLE when the turn starts and
    only becomes relevant once `confirmed` lands, so applying extractions in a
    single pass would silently discard the second half of what the user said.

    This is the behaviour the README leans on when it argues against a node
    graph, so it is asserted rather than assumed."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Great, thanks!", extractions=[
                    SlotExtraction(slot_name="confirmed", value=True, resolution="answered"),
                    SlotExtraction(slot_name="detail", value="the detail", resolution="answered"),
                ])
        ]
    )
    engine = TurnEngine(llm=fake)
    transcript = [_msg("agent", "Hello there")]

    outcome = await engine.handle_turn(new_state, toy_workflow, transcript + [_msg("user", "yes, the detail")])
    assert outcome.new_state.slots["confirmed"].status == SlotStatus.FILLED
    assert outcome.new_state.slots["detail"].status == SlotStatus.FILLED
    assert outcome.new_state.slots["detail"].value == "the detail"
    assert outcome.is_complete is True


async def test_extraction_order_does_not_decide_whether_a_cascade_applies(toy_workflow, new_state):
    """Same as above with the extractions reversed. The model chooses this
    order, so the engine must not depend on it."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Great, thanks!", extractions=[
                    SlotExtraction(slot_name="detail", value="the detail", resolution="answered"),
                    SlotExtraction(slot_name="confirmed", value=True, resolution="answered"),
                ])
        ]
    )
    outcome = await TurnEngine(llm=fake).handle_turn(
        new_state, toy_workflow, [_msg("agent", "Hello there"), _msg("user", "yes, the detail")]
    )
    assert outcome.new_state.slots["detail"].value == "the detail"


async def test_filled_slots_are_handed_to_the_provider_as_known_slots(toy_workflow, new_state):
    """The engine accepts revisions to FILLED slots, so it must also tell the
    provider they exist — otherwise it is waiting for a report the model has no
    way to know it should send."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Great — what detail?", extractions=[
                    SlotExtraction(slot_name="confirmed", value=True, resolution="answered")
                ]),
            TurnScript(agent_message="Go on?", extractions=[]),
        ]
    )
    engine = TurnEngine(llm=fake)

    outcome = await engine.handle_turn(new_state, toy_workflow, [_msg("user", "yes")])
    await engine.handle_turn(outcome.new_state, toy_workflow, [_msg("user", "hmm")])

    # Indexed by extraction call, not raw call: reply and extraction are
    # dispatched concurrently, so their relative order within a turn is not
    # deterministic.
    # First turn: nothing on file yet. Second: `confirmed` is filled and revisable.
    assert fake.extraction_calls[0]["known_slots"] == []
    assert fake.extraction_calls[1]["known_slots"] == ["confirmed"]
    assert fake.extraction_calls[1]["open_slots"] == ["detail"]


async def test_deferred_slots_are_also_offered_for_revision():
    """DEFERRED means 'stop asking', not 'stop listening' — if the user later
    volunteers the answer unprompted, the model needs to know the slot exists.

    Needs two independent slots: in the shared toy workflow, deferring the only
    askable slot completes the conversation before another turn can happen."""
    workflow = WorkflowDefinition(
        name="two_independent",
        objective="test",
        slots=[
            SlotDefinition(name="first", description="first", validate_value=_bool_only),
            SlotDefinition(name="second", description="second", validate_value=_bool_only),
        ],
        opening_messages={"en": "hi"},
        build_output=lambda state: _Unused(),
    )
    state = ConversationState(workflow_name=workflow.name)
    unresolved = TurnScript(agent_message="Sorry, was that a yes?", extractions=[SlotExtraction(slot_name="first", value=None, resolution="unresolved")])
    fake = ScriptedFakeLLMProvider(turn_script=[unresolved, unresolved, unresolved])
    engine = TurnEngine(llm=fake, max_attempts_per_slot=2)

    outcome = await engine.handle_turn(state, workflow, [_msg("user", "hmm")])
    outcome = await engine.handle_turn(outcome.new_state, workflow, [_msg("user", "hmm")])
    assert outcome.new_state.slots["first"].status == SlotStatus.DEFERRED

    await engine.handle_turn(outcome.new_state, workflow, [_msg("user", "actually yes")])
    assert fake.extraction_calls[-1]["known_slots"] == ["first"]
    assert fake.extraction_calls[-1]["open_slots"] == ["second"]


async def test_answered_with_no_value_is_logged_distinctly(toy_workflow, new_state):
    """`resolution='answered'` with `value=None` means the model thought it had
    an answer but sent nothing usable — a schema/prompt problem on our side, not
    an ambiguous user. It used to log identically to a genuine 'unresolved',
    which is what made the real cause hard to see in the event log."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Sorry, could you repeat that?", extractions=[
                    SlotExtraction(slot_name="confirmed", value=None, resolution="answered")
                ])
        ]
    )
    outcome = await TurnEngine(llm=fake).handle_turn(new_state, toy_workflow, [_msg("user", "yes")])

    events = [e for e in outcome.events if e.event_type == EventType.SLOT_NEEDS_CLARIFICATION]
    assert events[0].detail["reason"] == "answered_without_value"


def test_slot_extraction_value_is_typed_in_the_tool_schema():
    """Regression: `value: Any` renders as an unconstrained `{}` in the JSON
    schema handed to the model as a tool definition, so it had no idea what to
    put there and routinely omitted it. Every extraction then arrived as
    'answered' with no value and was discarded."""
    schema = SlotExtractions.model_json_schema()["$defs"]["SlotExtraction"]["properties"]["value"]

    types = {option.get("type") for option in schema["anyOf"]}
    assert types == {"boolean", "number", "string", "null"}
    assert "null ONLY when resolution is" in schema["description"]

    # Required (nullable, but not omittable): an optional field with
    # `default: null` is the easiest thing in a schema for a model to skip, and
    # smaller models skipped it constantly.
    assert "value" in SlotExtractions.model_json_schema()["$defs"]["SlotExtraction"]["required"]
    assert "default" not in schema


async def test_conversation_language_reaches_both_llm_calls(toy_workflow, new_state):
    """`context["language"]` is the only place a conversation's language lives,
    and both halves of a turn have to honour it — a Spanish reply paired with an
    English extraction prompt is how you get a bilingual agent by accident."""
    spanish = new_state.model_copy(update={"context": {**new_state.context, "language": "es"}})
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Claro.", extractions=[
                SlotExtraction(slot_name="confirmed", value=True, resolution="answered")
            ])
        ]
    )
    await TurnEngine(llm=fake).handle_turn(
        spanish, toy_workflow, [_msg("agent", "Hola"), _msg("user", "sí")]
    )
    assert {call["language"] for call in fake.calls} == {"es"}


async def test_language_defaults_to_english_when_context_says_nothing(toy_workflow, new_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Sure.", extractions=[
                SlotExtraction(slot_name="confirmed", value=True, resolution="answered")
            ])
        ]
    )
    await TurnEngine(llm=fake).handle_turn(
        new_state, toy_workflow, [_msg("agent", "Hi"), _msg("user", "yes")]
    )
    assert {call["language"] for call in fake.calls} == {"en"}


# --- Language is conversation state, not a slot ---------------------------------


def _spanish_request(state):
    return [_msg("agent", "Hi there"), _msg("user", "¿podemos hablar en español?")]


async def test_a_language_switch_is_persisted_to_context(toy_workflow, new_state):
    """The reply for *this* turn is already in the new language without any of
    this — the reply prompt tells the model to follow the user, and it does.
    What the extraction adds is memory, and memory is the whole point: chat
    holds no state between requests, so a switch that isn't written down
    survives exactly one turn and reverts on the next page load."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[TurnScript(agent_message="Claro, sigamos en español.", language="es")]
    )
    outcome = await TurnEngine(llm=fake).handle_turn(
        new_state, toy_workflow, _spanish_request(new_state)
    )

    assert outcome.new_state.context["language"] == "es"
    assert any(e.event_type == EventType.LANGUAGE_CHANGED for e in outcome.events)


async def test_the_next_turn_is_conducted_in_the_new_language(toy_workflow, new_state):
    """The switch has to reach the *prompt*, not merely the stored context."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Claro.", language="es"),
            TurnScript(agent_message="¿Y bien?"),
        ]
    )
    engine = TurnEngine(llm=fake)

    first = await engine.handle_turn(new_state, toy_workflow, _spanish_request(new_state))
    await engine.handle_turn(
        first.new_state, toy_workflow, [_msg("agent", "Claro."), _msg("user", "sí")]
    )

    assert [call["language"] for call in fake.extraction_calls] == ["en", "es"]


async def test_no_language_report_leaves_the_conversation_where_it_was(toy_workflow, new_state):
    """Omitting the field is the right answer on almost every turn, so it must
    be inert rather than resetting anything to a default."""
    spanish = new_state.model_copy(deep=True)
    spanish.context["language"] = "es"
    fake = ScriptedFakeLLMProvider(turn_script=[TurnScript(agent_message="Vale.")])

    outcome = await TurnEngine(llm=fake).handle_turn(
        spanish, toy_workflow, [_msg("agent", "Hola"), _msg("user", "sí")]
    )

    assert outcome.new_state.context["language"] == "es"
    assert not any(e.event_type == EventType.LANGUAGE_CHANGED for e in outcome.events)


async def test_reporting_the_unchanged_language_is_not_a_change(toy_workflow, new_state):
    """A model that helpfully reports the language every turn must not fill the
    event log with changes that did not happen."""
    spanish = new_state.model_copy(deep=True)
    spanish.context["language"] = "es"
    fake = ScriptedFakeLLMProvider(
        turn_script=[TurnScript(agent_message="Vale.", language="es")]
    )

    outcome = await TurnEngine(llm=fake).handle_turn(
        spanish, toy_workflow, [_msg("agent", "Hola"), _msg("user", "sí")]
    )

    assert not any(e.event_type == EventType.LANGUAGE_CHANGED for e in outcome.events)


def test_language_is_on_the_container_and_not_a_slot():
    """It is a property of the conversation, not an answer a workflow asked
    for — so it must never surface in a workflow's structured output, and must
    not be subject to the slot retry/defer lifecycle."""
    schema = SlotExtractions.model_json_schema()
    assert "language" in schema["properties"]
    assert "language" not in schema["$defs"]["SlotExtraction"]["properties"]
    # Omittable, unlike SlotExtraction.value: "not reported" has to be a legal
    # and meaningful answer here, because it is the answer nearly every turn.
    assert "language" not in schema.get("required", [])


async def test_rereporting_an_unchanged_value_is_not_an_event(toy_workflow, new_state):
    """Extraction models re-derive from the whole transcript and re-report
    values that are already on file. That is not a revision: state must not
    change and the event log must not record another SLOT_FILLED — six
    identical "filled" events for one answer make the admin log unreadable."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Got it.", extractions=[SlotExtraction(slot_name="confirmed", value=True, resolution="answered")]),
            TurnScript(agent_message="Anything else?", extractions=[SlotExtraction(slot_name="confirmed", value=True, resolution="answered")]),
        ]
    )
    engine = TurnEngine(llm=fake)
    transcript = [_msg("agent", "Hello there")]

    outcome1 = await engine.handle_turn(new_state, toy_workflow, transcript + [_msg("user", "yes")])
    assert outcome1.new_state.slots["confirmed"].status == SlotStatus.FILLED
    assert sum(e.event_type == EventType.SLOT_FILLED for e in outcome1.events) == 1

    outcome2 = await engine.handle_turn(
        outcome1.new_state, toy_workflow, transcript + [_msg("user", "nothing new")]
    )
    assert outcome2.new_state.slots["confirmed"].status == SlotStatus.FILLED
    assert outcome2.new_state.slots["confirmed"].value is True
    assert not any(e.event_type == EventType.SLOT_FILLED for e in outcome2.events)


async def test_a_genuinely_changed_value_still_lands_and_logs(toy_workflow, new_state):
    """The no-op guard must not swallow real revisions."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Got it.", extractions=[SlotExtraction(slot_name="confirmed", value=True, resolution="answered")]),
            TurnScript(agent_message="Updated.", extractions=[SlotExtraction(slot_name="confirmed", value=False, resolution="answered")]),
        ]
    )
    engine = TurnEngine(llm=fake)
    transcript = [_msg("agent", "Hello there")]

    outcome1 = await engine.handle_turn(new_state, toy_workflow, transcript + [_msg("user", "yes")])
    outcome2 = await engine.handle_turn(
        outcome1.new_state, toy_workflow, transcript + [_msg("user", "actually no")]
    )
    assert outcome2.new_state.slots["confirmed"].value is False
    assert any(e.event_type == EventType.SLOT_FILLED and e.slot_name == "confirmed" for e in outcome2.events)


async def test_rereported_value_is_a_noop_even_across_a_jsonb_round_trip():
    """A stored date comes back from the JSONB column as its ISO string, while
    the validator returns a `date` — the no-op comparison must not mistake that
    type difference for a revision, or every re-report of an unchanged date
    logs another SLOT_FILLED."""
    from datetime import date

    from engine.state import SlotState

    def to_date(value):
        return date.fromisoformat(str(value))

    workflow = WorkflowDefinition(
        name="t",
        objective="test",
        opening_messages={"en": "hi"},
        slots=[
            SlotDefinition(name="when", description="a date", validate_value=to_date),
            SlotDefinition(name="confirmed", description="yes/no", validate_value=_bool_only),
        ],
        build_output=lambda state: _Unused(),
    )
    state = ConversationState(
        workflow_name="t",
        slots={
            # What load_state actually hands the engine after Postgres: the
            # date is an ISO string, not a date object.
            "when": SlotState(name="when", status=SlotStatus.FILLED, value="2026-09-08"),
            "confirmed": SlotState(name="confirmed"),
        },
    )
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(
                agent_message="Noted.",
                extractions=[SlotExtraction(slot_name="when", value="2026-09-08", resolution="answered")],
            )
        ]
    )

    outcome = await TurnEngine(llm=fake).handle_turn(
        state, workflow, [_msg("agent", "hi"), _msg("user", "still the 8th")]
    )
    assert not any(e.event_type == EventType.SLOT_FILLED for e in outcome.events)
    assert outcome.new_state.slots["when"].status == SlotStatus.FILLED


# --- Knowledge base (RAG) ------------------------------------------------------


async def test_retrieved_passages_reach_the_reply_and_are_logged(toy_workflow, new_state):
    """Grounding is for the spoken half only: the record is built from what the
    employee said, and a policy document is not evidence about them."""
    from engine.knowledge import Passage
    from tests.support.fake_knowledge import ScriptedKnowledgeBase

    knowledge = ScriptedKnowledgeBase(
        [Passage(content="El alta médica la emite el INSS.", source="Guía IT, p. 12", score=0.61)]
    )
    fake = ScriptedFakeLLMProvider(turn_script=[TurnScript(agent_message="It's issued by the INSS.")])
    engine = TurnEngine(llm=fake, knowledge=knowledge)

    outcome = await engine.handle_turn(
        new_state, toy_workflow, [_msg("agent", "hi"), _msg("user", "what is the alta médica?")]
    )

    assert knowledge.queries == ["what is the alta médica?"]
    reply_call = next(c for c in fake.calls if c["method"] == "stream_reply")
    assert reply_call["passages"] == ["Guía IT, p. 12"]
    extraction_call = next(c for c in fake.calls if c["method"] == "extract_slots")
    assert extraction_call["passages"] == []

    retrieved = [e for e in outcome.events if e.event_type == EventType.KNOWLEDGE_RETRIEVED]
    assert len(retrieved) == 1
    assert retrieved[0].detail["sources"] == ["Guía IT, p. 12"]


async def test_an_unseeded_knowledge_base_changes_nothing(toy_workflow, new_state):
    """The whole point of making it optional: a reviewer who never runs the
    seed command gets the conversation that existed before RAG did."""
    from tests.support.fake_knowledge import ScriptedKnowledgeBase

    fake = ScriptedFakeLLMProvider(
        turn_script=[TurnScript(agent_message="Got it.", extractions=[SlotExtraction(slot_name="confirmed", value=True, resolution="answered")])]
    )
    engine = TurnEngine(llm=fake, knowledge=ScriptedKnowledgeBase([]))

    outcome = await engine.handle_turn(
        new_state, toy_workflow, [_msg("agent", "hi"), _msg("user", "yes")]
    )

    assert outcome.new_state.slots["confirmed"].value is True
    assert not any(e.event_type == EventType.KNOWLEDGE_RETRIEVED for e in outcome.events)
    reply_call = next(c for c in fake.calls if c["method"] == "stream_reply")
    assert reply_call["passages"] == []


async def test_no_knowledge_base_at_all_is_the_default(toy_workflow, new_state):
    fake = ScriptedFakeLLMProvider(turn_script=[TurnScript(agent_message="Got it.")])
    outcome = await TurnEngine(llm=fake).handle_turn(
        new_state, toy_workflow, [_msg("agent", "hi"), _msg("user", "hello?")]
    )
    assert outcome.agent_message == "Got it."
