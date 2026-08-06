from __future__ import annotations

from datetime import date

from engine.events import EventType
from engine.exceptions import LLMFailure
from engine.schema import FinalSynthesis, SlotExtraction
from engine.state import SlotStatus
from llm_providers.fake_provider import ScriptedFakeLLMProvider, TurnScript
from tests.workflows.conftest import (
    REVISED_RETURN,
    SCHEDULED_RETURN,
    make_engine,
    make_finalizer,
    msg,
)

TRANSCRIPT_SEED = [msg("agent", "Hi David, this is an automated check-in ahead of your return to work.")]


def _answer(slot_name, value):
    return SlotExtraction(slot_name=slot_name, value=value, resolution="answered")


def _unresolved(slot_name):
    return SlotExtraction(slot_name=slot_name, value=None, resolution="unresolved")


def _refused(slot_name):
    return SlotExtraction(slot_name=slot_name, value=None, resolution="refused")


# 1. Happy path -----------------------------------------------------------------


async def test_happy_path_all_slots_filled_in_one_turn(workflow, initial_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Perfect, thanks David — that's everything!", extractions=[
                    _answer("availability_confirmed", True),
                    _answer("return_date", SCHEDULED_RETURN),
                    _answer("medical_clearance", True),
                    _answer("accommodation_needed", False),
                    _answer("weekly_hours", 40),
                    _answer("shift_preference", "morning"),
                    _answer("manager_callback_requested", False),
                ])
        ],
        final_synthesis=FinalSynthesis(
            conversation_summary="David confirmed his return on schedule, cleared, no accommodations needed.",
            sentiment="positive",
        ),
    )
    engine = make_engine(fake)
    outcome = await engine.handle_turn(initial_state, workflow, TRANSCRIPT_SEED + [msg("user", "all good")])

    assert outcome.is_complete is True
    filled_slots = {e.slot_name for e in outcome.events if e.event_type == EventType.SLOT_FILLED}
    assert filled_slots == {
        "availability_confirmed",
        "return_date",
        "medical_clearance",
        "accommodation_needed",
        "weekly_hours",
        "shift_preference",
        "manager_callback_requested",
    }
    # The two conditional slots never opened, so the record says nothing
    # about them rather than saying no.
    for conditional in ("return_delay_reason", "callback_number"):
        assert outcome.new_state.slots[conditional].status == SlotStatus.NOT_APPLICABLE, conditional
    assert outcome.new_state.slots["accommodation_details"].status == SlotStatus.NOT_APPLICABLE

    output = (await make_finalizer(fake).finalize(outcome.new_state, workflow, TRANSCRIPT_SEED)).output
    assert output["employee_name"] == "David"
    assert output["return_status"] == "scheduled"
    assert output["return_date"] == SCHEDULED_RETURN
    assert output["medical_clearance"] is True
    assert output["requires_accommodation"] is False
    assert output["accommodation_details"] is None
    assert output["manager_follow_up"] is False
    assert output["shift_preference"] == "morning"
    assert output["weekly_hours"] == 40
    assert output["callback_number"] is None
    assert output["review_flags"] == []
    assert output["sentiment"] == "positive"


# 2. Delayed return ---------------------------------------------------------------


async def test_delayed_return_is_a_re_fill_not_a_new_slot(workflow, initial_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Got it — and would you like your manager to call you back?", extractions=[
                    _answer("availability_confirmed", True),
                    _answer("return_date", SCHEDULED_RETURN),
                    _answer("medical_clearance", True),
                    _answer("accommodation_needed", False),
                    _unresolved("manager_callback_requested"),
                ]),
            TurnScript(agent_message="Understood, noted the new date. Anything behind the delay?", extractions=[
                    _answer("return_date", REVISED_RETURN),
                    _answer("weekly_hours", 40),
                    _answer("shift_preference", "morning"),
                    _answer("manager_callback_requested", False),
                ]),
            TurnScript(agent_message="Thanks for letting me know — that's everything, David!", extractions=[
                    _answer("return_delay_reason", "physio signed me off for two more weeks"),
                ]),
        ]
    )
    engine = make_engine(fake)

    outcome1 = await engine.handle_turn(initial_state, workflow, TRANSCRIPT_SEED + [msg("user", "not sure yet")])
    assert outcome1.is_complete is False
    assert outcome1.new_state.slots["return_date"].value == date.fromisoformat(SCHEDULED_RETURN)
    # On schedule so far — no reason to ask why.
    assert outcome1.new_state.slots["return_delay_reason"].status == SlotStatus.NOT_APPLICABLE

    outcome2 = await engine.handle_turn(
        outcome1.new_state, workflow, TRANSCRIPT_SEED + [msg("user", "actually it's pushed back a fortnight, no callback needed")]
    )
    assert outcome2.new_state.slots["return_date"].value == date.fromisoformat(REVISED_RETURN)
    # The revision moved the date past the expected one, so the delay-reason
    # branch opens and the conversation stays open to ask it.
    assert outcome2.is_complete is False
    assert outcome2.new_state.slots["return_delay_reason"].status == SlotStatus.OPEN

    outcome3 = await engine.handle_turn(
        outcome2.new_state, workflow, TRANSCRIPT_SEED + [msg("user", "physio signed me off for two more weeks")]
    )
    assert outcome3.is_complete is True

    return_date_fills = [
        e for e in outcome1.events + outcome2.events + outcome3.events
        if e.event_type == EventType.SLOT_FILLED and e.slot_name == "return_date"
    ]
    assert len(return_date_fills) == 2

    output = (await make_finalizer(fake).finalize(outcome3.new_state, workflow, TRANSCRIPT_SEED)).output
    assert output["return_status"] == "delayed"
    assert output["return_date"] == REVISED_RETURN
    assert output["return_delay_reason"] == "physio signed me off for two more weeks"


# 3. Not medically cleared --------------------------------------------------------


async def test_not_medically_cleared_flags_manager_follow_up_regardless_of_callback(workflow, initial_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Thanks for letting us know, David.", extractions=[
                    _answer("availability_confirmed", True),
                    _answer("return_date", SCHEDULED_RETURN),
                    _answer("medical_clearance", False),
                    _answer("accommodation_needed", False),
                    _answer("weekly_hours", 40),
                    _answer("shift_preference", "morning"),
                    _answer("manager_callback_requested", False),
                ])
        ]
    )
    engine = make_engine(fake)
    outcome = await engine.handle_turn(initial_state, workflow, TRANSCRIPT_SEED + [msg("user", "not cleared yet")])

    assert outcome.is_complete is True
    output = (await make_finalizer(fake).finalize(outcome.new_state, workflow, TRANSCRIPT_SEED)).output
    assert output["medical_clearance"] is False
    assert output["manager_follow_up"] is True  # not requested, but flagged anyway


# 4a. Refusal mid-slot: immediate, no retry ---------------------------------------


async def test_refusal_marks_refused_with_no_retry(workflow, initial_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Got it — what accommodation would help?", extractions=[
                    _answer("availability_confirmed", True),
                    _answer("return_date", SCHEDULED_RETURN),
                    _answer("medical_clearance", True),
                    _answer("accommodation_needed", True),
                    _answer("weekly_hours", 20),
                    _answer("shift_preference", "morning"),
                    _answer("manager_callback_requested", True),
                    _answer("callback_number", "+34 600 123 456"),
                ]),
            TurnScript(agent_message="No problem, we won't ask again.", extractions=[_refused("accommodation_details")]),
        ]
    )
    engine = make_engine(fake)
    outcome1 = await engine.handle_turn(initial_state, workflow, TRANSCRIPT_SEED + [msg("user", "yes I need help")])
    assert outcome1.new_state.slots["accommodation_details"].status == SlotStatus.OPEN

    outcome2 = await engine.handle_turn(
        outcome1.new_state, workflow, TRANSCRIPT_SEED + [msg("user", "I'd rather not say")]
    )
    assert outcome2.new_state.slots["accommodation_details"].status == SlotStatus.REFUSED
    assert outcome2.new_state.slots["accommodation_details"].attempts == 0
    assert outcome2.is_complete is True


# 4b. Topic change mid-slot: re-asked, not dropped --------------------------------


async def test_topic_change_re_asks_instead_of_dropping_the_slot(workflow, initial_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(
                agent_message="No worries — before that, do you know when you'll be back?",
                extractions=[
                    _answer("availability_confirmed", True),
                    _unresolved("return_date"),
                    _answer("medical_clearance", True),
                    _answer("accommodation_needed", False),
                    _answer("weekly_hours", 40),
                    _answer("shift_preference", "morning"),
                    _answer("manager_callback_requested", False),
                ],
            ),
            TurnScript(agent_message="Great, thanks David!", extractions=[_answer("return_date", SCHEDULED_RETURN)]),
        ]
    )
    engine = make_engine(fake)
    outcome1 = await engine.handle_turn(
        initial_state, workflow, TRANSCRIPT_SEED + [msg("user", "actually, can we talk about my parking pass?")]
    )
    assert outcome1.new_state.slots["return_date"].status == SlotStatus.NEEDS_CLARIFICATION
    assert outcome1.is_complete is False

    outcome2 = await engine.handle_turn(outcome1.new_state, workflow, TRANSCRIPT_SEED + [msg("user", "sorry, in three weeks")])
    assert outcome2.new_state.slots["return_date"].status == SlotStatus.FILLED
    assert outcome2.is_complete is True


# 5. Ambiguous / incomplete answer -> deferred, unknown status --------------------


async def test_ambiguous_answer_defers_after_max_attempts(workflow, initial_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Could you give me a rough date?", extractions=[
                    _answer("availability_confirmed", True),
                    _unresolved("return_date"),
                    _answer("medical_clearance", True),
                    _answer("accommodation_needed", False),
                    _answer("weekly_hours", 40),
                    _answer("shift_preference", "morning"),
                    _answer("manager_callback_requested", False),
                ]),
            TurnScript(agent_message="No worries, we'll follow up on the exact date later.", extractions=[_unresolved("return_date")]),
        ]
    )
    engine = make_engine(fake, max_attempts_per_slot=2)
    outcome1 = await engine.handle_turn(initial_state, workflow, TRANSCRIPT_SEED + [msg("user", "not sure")])
    assert outcome1.new_state.slots["return_date"].status == SlotStatus.NEEDS_CLARIFICATION

    outcome2 = await engine.handle_turn(outcome1.new_state, workflow, TRANSCRIPT_SEED + [msg("user", "still not sure")])
    assert outcome2.new_state.slots["return_date"].status == SlotStatus.DEFERRED
    assert outcome2.is_complete is True

    output = (await make_finalizer(fake).finalize(outcome2.new_state, workflow, TRANSCRIPT_SEED)).output
    assert output["return_status"] == "unknown"
    assert output["return_date"] is None


# 6. Simulated LLM failure ---------------------------------------------------------


# Regression: state.slots is a plain dict, and Postgres JSONB does NOT
# preserve object key insertion order (it reorders keys internally). A slot's
# position must never be inferred from dict iteration order — only from
# workflow.slots, which is always stable Python source order.


async def test_open_slots_are_ordered_by_workflow_declaration_not_dict_order(workflow, initial_state):
    from engine.state import SlotState

    shuffled = dict(reversed(list(initial_state.slots.items()))) if initial_state.slots else {}
    # Simulate what a JSONB round trip can produce: slots present in some
    # order unrelated to workflow.slots (e.g. sorted by key length).
    initial_state.slots = shuffled | {
        slot.name: SlotState(name=slot.name) for slot in workflow.slots if slot.name not in shuffled
    }
    reordered = {name: initial_state.slots[name] for name in sorted(initial_state.slots, key=len)}
    initial_state.slots = reordered

    fake = ScriptedFakeLLMProvider(
        turn_script=[TurnScript(agent_message="...", extractions=[])]
    )
    engine = make_engine(fake)
    await engine.handle_turn(initial_state, workflow, TRANSCRIPT_SEED + [msg("user", "hi")])

    conditional = {"return_delay_reason", "accommodation_details", "callback_number"}
    expected_order = [s.name for s in workflow.slots if s.name not in conditional]
    actual_order = fake.calls[0]["open_slots"]
    assert actual_order == expected_order


# 7. Deferred yes/no slots must not collapse to a false negative -----------------


async def test_deferred_accommodation_is_unknown_not_a_false_no(workflow, initial_state):
    """Regression: a real run showed the LLM twice fail to classify a clear
    "yes, I need accommodation for X" as answered, deferring the slot after
    max attempts. build_output() used to coerce that deferred/never-resolved
    state to False via bool(None), making it indistinguishable from an
    explicit "no" — hiding exactly the case HR most needs to see."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Sorry, could you clarify if you'll need any accommodation?", extractions=[
                    _answer("availability_confirmed", True),
                    _answer("return_date", SCHEDULED_RETURN),
                    _answer("medical_clearance", True),
                    _unresolved("accommodation_needed"),
                    _answer("weekly_hours", 40),
                    _answer("shift_preference", "morning"),
                    _answer("manager_callback_requested", False),
                ]),
            TurnScript(agent_message="No worries, we'll follow up on that separately.", extractions=[_unresolved("accommodation_needed")]),
        ]
    )
    engine = make_engine(fake, max_attempts_per_slot=2)
    outcome1 = await engine.handle_turn(
        initial_state, workflow, TRANSCRIPT_SEED + [msg("user", "yes, I can't stand for long periods")]
    )
    outcome2 = await engine.handle_turn(
        outcome1.new_state, workflow, TRANSCRIPT_SEED + [msg("user", "not sure how to answer that")]
    )
    assert outcome2.new_state.slots["accommodation_needed"].status == SlotStatus.DEFERRED
    assert outcome2.is_complete is True

    output = (await make_finalizer(fake).finalize(outcome2.new_state, workflow, TRANSCRIPT_SEED)).output
    assert output["requires_accommodation"] is None
    assert output["accommodation_details"] is None
    assert output["manager_follow_up"] is True


async def test_deferred_medical_clearance_is_unknown_and_flags_follow_up(workflow, initial_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Could you confirm your medical clearance status?", extractions=[
                    _answer("availability_confirmed", True),
                    _answer("return_date", SCHEDULED_RETURN),
                    _unresolved("medical_clearance"),
                    _answer("accommodation_needed", False),
                    _answer("weekly_hours", 40),
                    _answer("shift_preference", "morning"),
                    _answer("manager_callback_requested", False),
                ]),
            TurnScript(agent_message="No worries, we'll follow up on that separately.", extractions=[_unresolved("medical_clearance")]),
        ]
    )
    engine = make_engine(fake, max_attempts_per_slot=2)
    outcome1 = await engine.handle_turn(initial_state, workflow, TRANSCRIPT_SEED + [msg("user", "hmm not sure")])
    outcome2 = await engine.handle_turn(outcome1.new_state, workflow, TRANSCRIPT_SEED + [msg("user", "still not sure")])
    assert outcome2.new_state.slots["medical_clearance"].status == SlotStatus.DEFERRED
    assert outcome2.is_complete is True

    output = (await make_finalizer(fake).finalize(outcome2.new_state, workflow, TRANSCRIPT_SEED)).output
    assert output["medical_clearance"] is None
    assert output["manager_follow_up"] is True


async def test_llm_failure_recovers_on_next_turn(workflow, initial_state):
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(reply_error=LLMFailure("upstream 503")),
            TurnScript(agent_message="Thanks David!", extractions=[
                    _answer("availability_confirmed", True),
                    _answer("return_date", SCHEDULED_RETURN),
                    _answer("medical_clearance", True),
                    _answer("accommodation_needed", False),
                    _answer("weekly_hours", 40),
                    _answer("shift_preference", "morning"),
                    _answer("manager_callback_requested", False),
                ]),
        ]
    )
    engine = make_engine(fake)

    outcome1 = await engine.handle_turn(initial_state, workflow, TRANSCRIPT_SEED + [msg("user", "hi")])
    assert outcome1.is_complete is False
    event_types = [e.event_type for e in outcome1.events]
    assert EventType.LLM_ERROR in event_types
    assert EventType.LLM_RETRY in event_types
    conditional = {"return_delay_reason", "accommodation_details", "callback_number"}
    assert all(
        s.status == SlotStatus.OPEN
        for name, s in outcome1.new_state.slots.items()
        if name not in conditional
    )

    outcome2 = await engine.handle_turn(outcome1.new_state, workflow, TRANSCRIPT_SEED + [msg("user", "hi, all good")])
    assert outcome2.is_complete is True


# 11. Multi-fact answer across a branch -------------------------------------------


async def test_a_branch_blocked_slot_is_offered_to_extraction_but_not_to_the_reply(
    workflow, initial_state
):
    """The engine could always apply both halves of "I need something, I can't
    lift anything heavy" in one turn — but only if the model reported both, and
    accommodation_details is NOT_APPLICABLE until its parent lands, so it was
    never in the prompt. With nowhere to put the detail, a real model put it in
    the yes/no slot instead, where the validator rejected it and took the parent
    down with it: one clear sentence, two empty fields.

    It goes to extraction only. In the reply prompt it would have the agent
    asking about branches that have not opened."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[TurnScript(agent_message="Noted.", extractions=[])]
    )
    await make_engine(fake).handle_turn(
        initial_state, workflow, TRANSCRIPT_SEED + [msg("user", "hello")]
    )

    extraction = fake.extraction_calls[0]
    assert "accommodation_details" in extraction["candidate_slots"]
    assert "accommodation_details" not in extraction["open_slots"]

    reply = [call for call in fake.calls if call["method"] == "stream_reply"][0]
    assert "accommodation_details" not in reply["open_slots"]
    assert not reply.get("candidate_slots")


async def test_one_utterance_can_answer_a_gating_slot_and_the_slot_it_gates(workflow, initial_state):
    """"Yes, I can't stand for long periods" answers accommodation_needed AND
    gives accommodation_details — but details is NOT_APPLICABLE until needed
    lands, both inside the same turn. Dropping the second half would re-ask
    something the employee already answered, which is exactly the behaviour the
    README cites when it argues against a node-graph framework."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(
                agent_message="Got it, I'll note that down.",
                extractions=[
                    _answer("availability_confirmed", True),
                    _answer("return_date", SCHEDULED_RETURN),
                    _answer("medical_clearance", True),
                    _answer("accommodation_needed", True),
                    _answer("accommodation_details", "avoid prolonged standing"),
                    _answer("weekly_hours", 20),
                    _answer("shift_preference", "morning"),
                    _answer("manager_callback_requested", False),
                ],
            )
        ],
        final_synthesis=FinalSynthesis(
            conversation_summary="David returns on schedule and needs to avoid prolonged standing.",
            sentiment="neutral",
        ),
    )
    outcome = await make_engine(fake).handle_turn(
        initial_state,
        workflow,
        TRANSCRIPT_SEED + [msg("user", "yes, though I can't stand for long periods")],
    )

    assert outcome.new_state.slots["accommodation_details"].status == SlotStatus.FILLED
    assert outcome.is_complete is True

    output = (await make_finalizer(fake).finalize(outcome.new_state, workflow, TRANSCRIPT_SEED)).output
    assert output["requires_accommodation"] is True
    assert output["accommodation_details"] == "avoid prolonged standing"
    assert output["weekly_hours"] == 20
    assert output["manager_follow_up"] is True


# 12. Giving up on a question nobody answers ---------------------------------------


async def test_a_stalled_conversation_finishes_with_the_unanswered_slot_deferred(
    workflow, initial_state
):
    """An employee who talks past a question forever used to hang the
    conversation open indefinitely.

    `attempts` cannot catch this: it only moves when an answer was tried and
    rejected, and here nothing is ever reported for the slot at all. So it sat
    OPEN at zero attempts, the conversation never completed, finalization never
    ran, and a record with a summary and a structured output was replaced by no
    record at all — a worse outcome than the one missing field.

    Finishing is the right call. A human interviewer also hangs up with
    something unasked, and DEFERRED says exactly that: not answered, not
    assumed, and visible to whoever reads the output."""
    answered_everything_but_the_reason = [
        _answer("availability_confirmed", True),
        _answer("return_date", REVISED_RETURN),
        _answer("medical_clearance", True),
        _answer("accommodation_needed", False),
        _answer("weekly_hours", 40),
        _answer("shift_preference", "morning"),
        _answer("manager_callback_requested", False),
    ]
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Got it.", extractions=answered_everything_but_the_reason),
            # The employee keeps talking, and none of it is the delay reason.
            TurnScript(agent_message="Sure. And what held it up?", extractions=[]),
            TurnScript(agent_message="No problem. Was there a reason for the delay?", extractions=[]),
            TurnScript(agent_message="Understood.", extractions=[]),
            TurnScript(agent_message="No problem at all.", extractions=[]),
        ],
        final_synthesis=FinalSynthesis(
            conversation_summary="David returns a week late; no reason given.", sentiment="neutral"
        ),
    )
    engine = make_engine(fake)

    # Three barren turns set the counter; the fourth is the one that acts on it,
    # because the sweep runs when the next turn is planned.
    state = initial_state
    for _ in range(5):
        outcome = await engine.handle_turn(state, workflow, TRANSCRIPT_SEED + [msg("user", "thanks")])
        state = outcome.new_state

    assert outcome.is_complete is True
    assert state.slots["return_delay_reason"].status == SlotStatus.DEFERRED

    deferrals = [
        e for e in outcome.events
        if e.event_type == EventType.SLOT_DEFERRED and e.slot_name == "return_delay_reason"
    ]
    assert deferrals[0].detail["reason"] == "conversation_stalled"

    # Deferred is not the same as answered: the reason stays absent from the
    # record rather than being filled in with a guess, and a human is asked to
    # close the loop.
    output = (await make_finalizer(fake).finalize(state, workflow, TRANSCRIPT_SEED)).output
    assert output["return_delay_reason"] is None
    assert output["return_status"] == "delayed"


async def test_progress_resets_the_stall_counter(workflow, initial_state):
    """Otherwise a long conversation would give up on its own back half: a slot
    at the end of a ten-slot workflow waits many turns through nobody's fault,
    and that is queueing, not stalling. Only turns that record nothing count."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Right.", extractions=[_answer("availability_confirmed", True)]),
            TurnScript(agent_message="Right.", extractions=[]),
            TurnScript(agent_message="Right.", extractions=[]),
            TurnScript(agent_message="Right.", extractions=[_answer("return_date", SCHEDULED_RETURN)]),
            TurnScript(agent_message="Right.", extractions=[]),
        ]
    )
    engine = make_engine(fake)

    state = initial_state
    for _ in range(5):
        outcome = await engine.handle_turn(state, workflow, TRANSCRIPT_SEED + [msg("user", "mm")])
        state = outcome.new_state

    # Five turns, but never three barren ones in a row.
    assert state.turns_without_progress == 1
    assert outcome.is_complete is False
    assert state.slots["medical_clearance"].status == SlotStatus.OPEN


async def test_an_extraction_outage_does_not_count_as_the_employee_stalling(
    workflow, initial_state
):
    """An exhausted API account deferred every slot in a three-turn
    conversation and filed it as complete.

    The stall counter is evidence about the *employee* — that they are not
    going to answer what is being asked. A failure on our side is evidence
    about us, and counting it turned a temporary outage into a permanently
    thin record, which is the one thing a record must never be. Failed turns
    are not counted, and the per-slot ceiling is given back too, since
    `plan_turn` ticks it before anyone knows the call will fail."""
    fake = ScriptedFakeLLMProvider(
        turn_script=[
            TurnScript(agent_message="Right.", extraction_error=LLMFailure("402 out of credits")),
            TurnScript(agent_message="Right.", extraction_error=LLMFailure("402 out of credits")),
            TurnScript(agent_message="Right.", extraction_error=LLMFailure("402 out of credits")),
            TurnScript(agent_message="Right.", extraction_error=LLMFailure("402 out of credits")),
        ]
    )
    engine = make_engine(fake)

    state = initial_state
    for _ in range(4):
        outcome = await engine.handle_turn(state, workflow, TRANSCRIPT_SEED + [msg("user", "yes")])
        state = outcome.new_state

    assert state.turns_without_progress == 0
    assert outcome.is_complete is False
    assert not [e for e in outcome.events if e.event_type == EventType.SLOT_DEFERRED]
    assert state.slots["return_date"].status == SlotStatus.OPEN
    assert state.slots["return_date"].turns_open == 0
