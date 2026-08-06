from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, Field

from engine.state import ConversationState
from workflows.common import slot_date, slot_value

CLEARANCE_WARNING_DAYS = 14
"""How close a return has to be before missing clearance is worth flagging.

Not a rule about medicine — a rule about how much time is left to do something
about it. Two weeks out, a missing clearance is still fixable by a phone call."""


class EmployeeReturnOutput(BaseModel):
    employee_name: str
    return_status: Literal["scheduled", "delayed", "overdue", "unknown"]
    return_date: date | None
    return_delay_reason: str | None
    medical_clearance: bool | None
    # None means the employee never gave a clear answer (deferred/refused) —
    # deliberately distinct from an explicit "no", which is False.
    requires_accommodation: bool | None
    accommodation_details: str | None
    weekly_hours: int | None
    shift_preference: str | None
    callback_number: str | None
    manager_follow_up: bool
    review_flags: list[str] = Field(default_factory=list)
    # Filled in by FinalizationEngine after this model is built — never
    # re-derived from slot state, so placeholders here are never seen by a caller.
    conversation_summary: str = ""
    sentiment: Literal["positive", "neutral", "negative"] = "neutral"


def _derive_return_status(state: ConversationState, return_date_value: date | None) -> str:
    if return_date_value is None:
        return "unknown"
    if return_date_value < date.today():
        # Distinct from "delayed", which is a date that moved. This one has not
        # moved — it has gone by, and the employee is still not back.
        return "overdue"
    expected = state.context.get("expected_return_date")
    if expected is not None:
        expected_date = expected if isinstance(expected, date) else date.fromisoformat(str(expected))
        if return_date_value != expected_date:
            return "delayed"
    return "scheduled"


def _review_flags(
    return_date_value: date | None,
    return_delay_reason: str | None,
    medical_clearance: bool | None,
    accommodation_needed: bool | None,
    accommodation_details: str | None,
    manager_callback: bool | None,
    callback_number: str | None,
) -> list[str]:
    """Contradictions and gaps that no single slot's validator can see.

    `SlotDefinition.validate_value` takes a value and nothing else, by design —
    it cannot know that a return date is a fortnight away while clearance is
    still missing, because that fact lives in two slots at once. This is where
    that check belongs, and it deliberately *flags* rather than rejects: none
    of these are the employee getting something wrong. They are combinations a
    human should look at, and arguing with a caller about them on the phone
    would be both useless and rude."""
    flags: list[str] = []

    if return_date_value is not None and return_date_value < date.today():
        flags.append(
            "return_date_has_passed"
            if return_delay_reason
            else "return_date_has_passed_and_unexplained"
        )

    if (
        return_date_value is not None
        and return_date_value >= date.today()
        and return_date_value <= date.today() + timedelta(days=CLEARANCE_WARNING_DAYS)
        and medical_clearance is not True
    ):
        flags.append("returning_soon_without_confirmed_clearance")

    if accommodation_needed is True and not accommodation_details:
        flags.append("accommodation_needed_but_not_described")

    if manager_callback is True and not callback_number:
        flags.append("callback_requested_without_a_number")

    return flags


def build_output(state: ConversationState) -> EmployeeReturnOutput:
    # slot_date, not slot_value: a persisted date comes back as a string.
    return_date_value = slot_date(state, "return_date")
    # slot_value() returns None for anything not FILLED (deferred/refused
    # included) — kept as None here rather than coerced to False/True, so a
    # slot we gave up on isn't indistinguishable from an explicit answer.
    return_delay_reason_value = slot_value(state, "return_delay_reason")
    medical_clearance_value = slot_value(state, "medical_clearance")
    accommodation_needed_value = slot_value(state, "accommodation_needed")
    accommodation_details_value = slot_value(state, "accommodation_details")
    weekly_hours_value = slot_value(state, "weekly_hours")
    shift_preference_value = slot_value(state, "shift_preference")
    manager_callback_value = slot_value(state, "manager_callback_requested")
    callback_number_value = slot_value(state, "callback_number")

    manager_follow_up = (
        bool(manager_callback_value)
        # Not confirmed True (i.e. explicit False, or never resolved) —
        # either way it's worth a human look, same as an explicit "no".
        or medical_clearance_value is not True
        # Not confirmed False (i.e. explicit True, or never resolved) —
        # a possible accommodation need we couldn't pin down still warrants
        # follow-up, unlike a confirmed "no accommodation needed".
        or accommodation_needed_value is not False
    )

    return EmployeeReturnOutput(
        employee_name=state.context.get("employee_name", ""),
        return_status=_derive_return_status(state, return_date_value),
        return_date=return_date_value,
        return_delay_reason=return_delay_reason_value,
        medical_clearance=medical_clearance_value,
        requires_accommodation=accommodation_needed_value,
        accommodation_details=accommodation_details_value,
        weekly_hours=weekly_hours_value,
        shift_preference=shift_preference_value,
        callback_number=callback_number_value,
        manager_follow_up=manager_follow_up,
        review_flags=_review_flags(
            return_date_value,
            return_delay_reason_value,
            medical_clearance_value,
            accommodation_needed_value,
            accommodation_details_value,
            manager_callback_value,
            callback_number_value,
        ),
    )
