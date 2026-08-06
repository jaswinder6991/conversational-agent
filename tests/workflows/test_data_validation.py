"""The validators as the real workflows use them, through the real engine.

`test_validators.py` checks each validator in isolation; this checks what
happens to a conversation when one of them fires — which slot moves, which
branch opens, and what ends up in the structured output.
"""

from __future__ import annotations

from datetime import date, timedelta

from engine.events import EventType
from engine.state import SlotStatus
from engine.schema import FinalSynthesis, SlotExtraction
from llm_providers.fake_provider import ScriptedFakeLLMProvider, TurnScript
from tests.workflows.conftest import (
    IMMINENT_RETURN,
    OVERDUE_RETURN,
    SCHEDULED_RETURN,
    make_engine,
    make_finalizer,
    msg,
)

SEED = [msg("agent", "Hi David, this is an automated check-in.")]


def _answer(slot_name, value):
    return SlotExtraction(slot_name=slot_name, value=value, resolution="answered")


def _fake(*turns, summary="", sentiment="neutral"):
    return ScriptedFakeLLMProvider(
        turn_script=list(turns),
        final_synthesis=FinalSynthesis(conversation_summary=summary, sentiment=sentiment),
    )


# --- A past return date is a branch, not a rejection -----------------------------


async def test_an_overdue_return_date_opens_the_delay_question(workflow, initial_state):
    """The distinction the whole date design turns on. A return date that has
    already gone by is the most useful thing anyone says on this call — the
    employee was due back and is still on the phone to an automated check-in.
    Rejecting it as "in the past" would throw exactly that away."""
    fake = _fake(
        TurnScript(
            agent_message="Sorry to hear that — what's held things up?",
            extractions=[
                _answer("availability_confirmed", True),
                _answer("return_date", OVERDUE_RETURN),
            ],
        )
    )
    outcome = await make_engine(fake).handle_turn(
        initial_state, workflow, SEED + [msg("user", "I was meant to be back last week")]
    )

    assert outcome.new_state.slots["return_date"].status == SlotStatus.FILLED
    assert outcome.new_state.slots["return_delay_reason"].status == SlotStatus.OPEN
    assert outcome.is_complete is False


async def test_an_overdue_return_reaches_the_output_as_its_own_status(workflow, initial_state):
    """'overdue' is not 'delayed'. A delayed date moved; an overdue one did
    not — it went by, and the person still is not back."""
    fake = _fake(
        TurnScript(
            agent_message="Understood.",
            extractions=[
                _answer("availability_confirmed", True),
                _answer("return_date", OVERDUE_RETURN),
                _answer("return_delay_reason", "still waiting on a physio referral"),
                _answer("medical_clearance", False),
                _answer("accommodation_needed", False),
                _answer("weekly_hours", 40),
                _answer("shift_preference", "no preference"),
                _answer("manager_callback_requested", False),
            ],
        )
    )
    outcome = await make_engine(fake).handle_turn(
        initial_state, workflow, SEED + [msg("user", "still waiting on physio")]
    )
    assert outcome.is_complete is True

    output = (await make_finalizer(fake).finalize(outcome.new_state, workflow, SEED)).output
    assert output["return_status"] == "overdue"
    assert output["return_delay_reason"] == "still waiting on a physio referral"
    assert "return_date_has_passed" in output["review_flags"]


async def test_an_overdue_return_with_no_reason_is_flagged_differently(workflow, initial_state):
    fake = _fake(
        TurnScript(
            agent_message="No problem.",
            extractions=[
                _answer("availability_confirmed", True),
                _answer("return_date", OVERDUE_RETURN),
                SlotExtraction(
                    slot_name="return_delay_reason", value=None, resolution="refused"
                ),
                _answer("medical_clearance", True),
                _answer("accommodation_needed", False),
                _answer("weekly_hours", 40),
                _answer("shift_preference", "morning"),
                _answer("manager_callback_requested", False),
            ],
        )
    )
    outcome = await make_engine(fake).handle_turn(
        initial_state, workflow, SEED + [msg("user", "I'd rather not go into it")]
    )
    output = (await make_finalizer(fake).finalize(outcome.new_state, workflow, SEED)).output
    assert "return_date_has_passed_and_unexplained" in output["review_flags"]


# --- Cross-slot checks that no single validator could make -----------------------


async def test_returning_within_a_fortnight_without_clearance_is_flagged(workflow, initial_state):
    """Neither slot is wrong on its own. The return date is a fine date and
    "not cleared yet" is a fine answer — it is the pair that needs a human,
    and `validate_value(value)` cannot see a pair."""
    fake = _fake(
        TurnScript(
            agent_message="Thanks David.",
            extractions=[
                _answer("availability_confirmed", True),
                _answer("return_date", IMMINENT_RETURN),
                _answer("medical_clearance", False),
                _answer("accommodation_needed", False),
                _answer("weekly_hours", 40),
                _answer("shift_preference", "morning"),
                _answer("manager_callback_requested", False),
            ],
        )
    )
    outcome = await make_engine(fake).handle_turn(
        initial_state, workflow, SEED + [msg("user", "next week, still waiting on the note")]
    )
    output = (await make_finalizer(fake).finalize(outcome.new_state, workflow, SEED)).output
    assert "returning_soon_without_confirmed_clearance" in output["review_flags"]


async def test_a_callback_with_no_number_is_flagged_rather_than_blocked(workflow, initial_state):
    """The conversation is allowed to finish. Someone who wants a callback and
    would not give a number has still told us something worth acting on, and
    refusing to hang up until they do would be the wrong system."""
    fake = _fake(
        TurnScript(
            agent_message="Of course.",
            extractions=[
                _answer("availability_confirmed", True),
                _answer("return_date", SCHEDULED_RETURN),
                _answer("medical_clearance", True),
                _answer("accommodation_needed", False),
                _answer("weekly_hours", 40),
                _answer("shift_preference", "morning"),
                _answer("manager_callback_requested", True),
                SlotExtraction(slot_name="callback_number", value=None, resolution="refused"),
            ],
        )
    )
    outcome = await make_engine(fake).handle_turn(
        initial_state, workflow, SEED + [msg("user", "yes please, but you have my number")]
    )
    assert outcome.is_complete is True

    output = (await make_finalizer(fake).finalize(outcome.new_state, workflow, SEED)).output
    assert "callback_requested_without_a_number" in output["review_flags"]


# --- Normalisation ---------------------------------------------------------------


async def test_a_spoken_shift_is_normalised_before_it_is_stored(workflow, initial_state):
    fake = _fake(
        TurnScript(
            agent_message="Noted.",
            extractions=[
                _answer("availability_confirmed", True),
                _answer("return_date", SCHEDULED_RETURN),
                _answer("medical_clearance", True),
                _answer("accommodation_needed", False),
                _answer("weekly_hours", 40),
                _answer("shift_preference", "mornings if that's possible"),
                _answer("manager_callback_requested", False),
            ],
        )
    )
    outcome = await make_engine(fake).handle_turn(
        initial_state, workflow, SEED + [msg("user", "mornings if that's possible")]
    )

    assert outcome.new_state.slots["shift_preference"].value == "morning"
    fill = next(
        e
        for e in outcome.events
        if e.event_type == EventType.SLOT_FILLED and e.slot_name == "shift_preference"
    )
    # Both, because the record and the transcript no longer agree word for word.
    assert fill.detail["value"] == "morning"
    assert fill.detail["raw"] == "mornings if that's possible"


async def test_an_invented_shift_is_rejected_and_explained(workflow, initial_state):
    """A closed vocabulary is the one place a model's wrong answer arrives
    looking exactly like a right one."""
    fake = _fake(
        TurnScript(
            agent_message="Sorry, which shift did you mean?",
            extractions=[_answer("shift_preference", "weekends only")],
        )
    )
    outcome = await make_engine(fake).handle_turn(
        initial_state, workflow, SEED + [msg("user", "weekends only")]
    )

    slot = outcome.new_state.slots["shift_preference"]
    assert slot.status == SlotStatus.NEEDS_CLARIFICATION
    assert "morning" in slot.last_error and "afternoon" in slot.last_error


async def test_a_misheard_number_of_hours_is_rejected_with_the_range(workflow, initial_state):
    fake = _fake(
        TurnScript(
            agent_message="How many hours was that?",
            extractions=[
                _answer("accommodation_needed", True),
                _answer("weekly_hours", 2000),
            ],
        )
    )
    outcome = await make_engine(fake).handle_turn(
        initial_state, workflow, SEED + [msg("user", "twenty hours")]
    )

    slot = outcome.new_state.slots["weekly_hours"]
    assert slot.status == SlotStatus.NEEDS_CLARIFICATION
    assert "1–40" in slot.last_error


async def test_a_return_date_a_year_out_is_rejected_as_a_wrong_year(workflow, initial_state):
    """The failure that actually happened on a live run: "the 1st of September"
    resolved against the model's training data instead of today."""
    wrong_year = (date.today() + timedelta(days=400)).isoformat()
    fake = _fake(
        TurnScript(
            agent_message="Sorry, which date was that?",
            extractions=[_answer("return_date", wrong_year)],
        )
    )
    outcome = await make_engine(fake).handle_turn(
        initial_state, workflow, SEED + [msg("user", "the first of September")]
    )

    slot = outcome.new_state.slots["return_date"]
    assert slot.status == SlotStatus.NEEDS_CLARIFICATION
    assert wrong_year in slot.last_error
    # And the branch it would have opened stays shut, because nothing was stored.
    assert outcome.new_state.slots["return_delay_reason"].status == SlotStatus.NOT_APPLICABLE
