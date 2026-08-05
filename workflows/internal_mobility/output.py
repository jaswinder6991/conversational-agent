from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel

from engine.state import ConversationState
from workflows.common import slot_value


class InternalMobilityOutput(BaseModel):
    employee_name: str
    current_location: str
    target_location: str
    mobility_status: Literal["interested", "not_interested", "unknown"]
    earliest_available_date: date | None
    relocation_support_needed: bool | None
    support_details: str | None
    decline_reason: str | None
    recruiter_follow_up: bool
    # Filled in by FinalizationEngine after this model is built — see
    # WorkflowDefinition.build_output.
    conversation_summary: str = ""
    sentiment: Literal["positive", "neutral", "negative"] = "neutral"


def _mobility_status(open_to_relocation: bool | None) -> str:
    if open_to_relocation is True:
        return "interested"
    if open_to_relocation is False:
        return "not_interested"
    # Deferred or refused. Not the same as a no, and the caller must be able to
    # tell the difference — an employee who dodged the question is not an
    # employee who declined it.
    return "unknown"


def build_output(state: ConversationState) -> InternalMobilityOutput:
    open_to_relocation = slot_value(state, "open_to_relocation")
    earliest_available_date = slot_value(state, "earliest_available_date")
    relocation_support_needed = slot_value(state, "relocation_support_needed")
    support_details = slot_value(state, "support_details")
    decline_reason = slot_value(state, "decline_reason")

    # A recruiter's time is the scarce thing, so this is deliberately narrow:
    # it flags conversations where a human has something to *do*, not every
    # conversation that happened.
    recruiter_follow_up = (
        # Interested — somebody has to progress it.
        open_to_relocation is True
        # Never got a clear answer either way. Worth one human attempt rather
        # than being silently filed as a no.
        or open_to_relocation is None
        # Declined, and we didn't learn why. A reason is what makes a decline
        # useful (compensation? location? timing?); without one there's nothing
        # to act on, so ask a human to close the loop.
        or (open_to_relocation is False and decline_reason is None)
    )

    return InternalMobilityOutput(
        employee_name=state.context.get("employee_name", ""),
        current_location=state.context.get("current_location", ""),
        target_location=state.context.get("new_location", ""),
        mobility_status=_mobility_status(open_to_relocation),
        earliest_available_date=earliest_available_date,
        relocation_support_needed=relocation_support_needed,
        support_details=support_details,
        decline_reason=decline_reason,
        recruiter_follow_up=recruiter_follow_up,
    )
