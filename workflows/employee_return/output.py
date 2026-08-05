from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel

from engine.state import ConversationState
from workflows.common import slot_value


class EmployeeReturnOutput(BaseModel):
    employee_name: str
    return_status: Literal["scheduled", "delayed", "unknown"]
    return_date: date | None
    medical_clearance: bool | None
    # None means the employee never gave a clear answer (deferred/refused) —
    # deliberately distinct from an explicit "no", which is False.
    requires_accommodation: bool | None
    accommodation_details: str | None
    manager_follow_up: bool
    # Filled in by FinalizationEngine after this model is built — never
    # re-derived from slot state, so placeholders here are never seen by a caller.
    conversation_summary: str = ""
    sentiment: Literal["positive", "neutral", "negative"] = "neutral"


def _derive_return_status(state: ConversationState, return_date_value: date | None) -> str:
    if return_date_value is None:
        return "unknown"
    expected = state.context.get("expected_return_date")
    if expected is not None:
        expected_date = expected if isinstance(expected, date) else date.fromisoformat(str(expected))
        if return_date_value != expected_date:
            return "delayed"
    return "scheduled"


def build_output(state: ConversationState) -> EmployeeReturnOutput:
    return_date_value = slot_value(state, "return_date")
    # slot_value() returns None for anything not FILLED (deferred/refused
    # included) — kept as None here rather than coerced to False/True, so a
    # slot we gave up on isn't indistinguishable from an explicit answer.
    medical_clearance_value = slot_value(state, "medical_clearance")
    accommodation_needed_value = slot_value(state, "accommodation_needed")
    accommodation_details_value = slot_value(state, "accommodation_details")
    manager_callback_value = slot_value(state, "manager_callback_requested")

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
        medical_clearance=medical_clearance_value,
        requires_accommodation=accommodation_needed_value,
        accommodation_details=accommodation_details_value,
        manager_follow_up=manager_follow_up,
    )
