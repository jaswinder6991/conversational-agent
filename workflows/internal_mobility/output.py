from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from engine.state import ConversationState
from workflows.common import slot_date, slot_value


class InternalMobilityOutput(BaseModel):
    employee_name: str
    city: str
    current_site: str
    preferred_site: str | None
    mobility_status: Literal["interested", "not_interested", "unknown"]
    earliest_available_date: date | None
    max_commute_minutes: int | None
    support_needed: bool | None
    support_details: str | None
    decline_reason: str | None
    recruiter_follow_up: bool
    review_flags: list[str] = Field(default_factory=list)
    # Filled in by FinalizationEngine after this model is built — see
    # WorkflowDefinition.build_output.
    conversation_summary: str = ""
    sentiment: Literal["positive", "neutral", "negative"] = "neutral"


def _mobility_status(open_to_transfer: bool | None) -> str:
    if open_to_transfer is True:
        return "interested"
    if open_to_transfer is False:
        return "not_interested"
    # Deferred or refused. Not the same as a no, and the caller must be able to
    # tell the difference — an employee who dodged the question is not an
    # employee who declined it.
    return "unknown"


def _review_flags(
    state: ConversationState,
    open_to_transfer: bool | None,
    preferred_site: str | None,
    support_needed: bool | None,
    support_details: str | None,
) -> list[str]:
    """Checks that need more than one value, so no slot validator can make them.

    The first is the reason this function exists. `preferred_site` validates
    against the company's site list, which is a fixed fact — but "not the one
    you already work at" depends on `context`, which a `validate_value(value)`
    signature cannot see. Rejecting it mid-call would be wrong anyway: someone
    who says the site they already work at has almost certainly misheard the
    question, and the useful response is a human reading the transcript, not an
    automated argument."""
    flags: list[str] = []

    current_site = state.context.get("current_site")
    if preferred_site and current_site and preferred_site == current_site:
        flags.append("preferred_site_is_where_they_already_work")

    if open_to_transfer is True and not preferred_site:
        flags.append("interested_but_no_site_chosen")

    if support_needed is True and not support_details:
        flags.append("support_needed_but_not_described")

    return flags


def build_output(state: ConversationState) -> InternalMobilityOutput:
    open_to_transfer = slot_value(state, "open_to_transfer")
    preferred_site = slot_value(state, "preferred_site")
    earliest_available_date = slot_date(state, "earliest_available_date")
    max_commute_minutes = slot_value(state, "max_commute_minutes")
    support_needed = slot_value(state, "support_needed")
    support_details = slot_value(state, "support_details")
    decline_reason = slot_value(state, "decline_reason")

    # A recruiter's time is the scarce thing, so this is deliberately narrow:
    # it flags conversations where a human has something to *do*, not every
    # conversation that happened.
    recruiter_follow_up = (
        # Interested — somebody has to progress it.
        open_to_transfer is True
        # Never got a clear answer either way. Worth one human attempt rather
        # than being silently filed as a no.
        or open_to_transfer is None
        # Declined, and we didn't learn why. A reason is what makes a decline
        # useful (commute? shift times? they just like it here?); without one
        # there's nothing to act on, so ask a human to close the loop.
        or (open_to_transfer is False and decline_reason is None)
    )

    return InternalMobilityOutput(
        employee_name=state.context.get("employee_name", ""),
        city=state.context.get("city", ""),
        current_site=state.context.get("current_site", ""),
        preferred_site=preferred_site,
        mobility_status=_mobility_status(open_to_transfer),
        earliest_available_date=earliest_available_date,
        max_commute_minutes=max_commute_minutes,
        support_needed=support_needed,
        support_details=support_details,
        decline_reason=decline_reason,
        recruiter_follow_up=recruiter_follow_up,
        review_flags=_review_flags(
            state, open_to_transfer, preferred_site, support_needed, support_details
        ),
    )
