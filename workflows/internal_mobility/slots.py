from __future__ import annotations

from engine.state import ConversationState
from engine.workflow import SlotDefinition
from workflows.common import (
    bounded_int,
    date_within,
    non_empty_str,
    one_of,
    slot_value,
    to_bool,
)
from workflows.internal_mobility.sites import SITE_SYNONYMS, SITES


def _interested(state: ConversationState) -> bool:
    return slot_value(state, "open_to_transfer") is True


def _declined(state: ConversationState) -> bool:
    """The inverse branch: only ask why once they've actually said no.

    Note this is `is False`, not `not _interested(...)`. An unanswered slot
    reads as None, and None must leave this closed — otherwise the agent asks
    someone why they're declining before they have declined anything."""
    return slot_value(state, "open_to_transfer") is False


def _needs_support(state: ConversationState) -> bool:
    return slot_value(state, "support_needed") is True


OPEN_TO_TRANSFER = SlotDefinition(
    name="open_to_transfer",
    description=(
        "Whether the employee is open in principle to moving to one of the company's "
        "other sites in the same city. 'I'd consider it' or 'maybe, depending where' "
        "counts as yes — the details are captured separately."
    ),
    validate_value=to_bool,
)

PREFERRED_SITE = SlotDefinition(
    name="preferred_site",
    description=(
        "Which site the employee would prefer to move to. It must be one of exactly "
        f"these: {', '.join(SITES)}. If they name somewhere that is not on that list, "
        "or say 'anywhere', do not pick one for them — report the slot as unresolved."
    ),
    is_relevant=_interested,
    # The validator that earns its keep against a language model. A wrong date
    # comes back malformed; a wrong site comes back *plausible* — asked which
    # office someone picked, a model will happily produce a real-sounding
    # Barcelona neighbourhood the company has no building in, and every layer
    # downstream would accept it. Membership in a closed list is the only thing
    # that catches that.
    validate_value=one_of(SITES, synonyms=SITE_SYNONYMS),
)

MAX_COMMUTE_MINUTES = SlotDefinition(
    name="max_commute_minutes",
    description=(
        "The longest one-way commute in minutes the employee would accept, as a whole "
        "number. They usually give it as a rough figure — 'about forty minutes', 'no "
        "more than half an hour'. Record the number of minutes only."
    ),
    is_relevant=_interested,
    # Two hours one way is already beyond anything anyone accepts, and five
    # minutes is below anything anyone says out loud. The range is not really
    # about commuting: it is there to catch speech-to-text turning "forty" into
    # 4014, which on a phone line it does.
    validate_value=bounded_int(5, 120, unit="minutes"),
)

EARLIEST_AVAILABLE_DATE = SlotDefinition(
    name="earliest_available_date",
    description=(
        "The earliest date the employee could realistically start at the new site, "
        "as an ISO date (YYYY-MM-DD). If they later revise it, extract the new date here "
        "again rather than treating it as a different question."
    ),
    is_relevant=_interested,
    # No backward window at all, unlike the return-date slot. There is no
    # reading of "I could start last March" that means anything, so a past date
    # here is a mishearing rather than a fact — and the right response is to ask
    # again, not to record it and branch on it.
    validate_value=date_within(days_before=0, days_after=365),
)

SUPPORT_NEEDED = SlotDefinition(
    name="support_needed",
    description=(
        "Whether the employee would need any practical help to make the move work — a "
        "transport pass, parking, a change of shift times to fit school runs or "
        "childcare, help with the first month's travel costs. This slot is yes or no "
        "ONLY. What they need goes in support_details, so 'a travel pass and a later "
        "start' is a true here, not a value."
    ),
    is_relevant=_interested,
    validate_value=to_bool,
)

SUPPORT_DETAILS = SlotDefinition(
    name="support_details",
    description=(
        "A short description of the help the employee needs to make the move work "
        "(e.g. 'a metro pass, and a later start so I can do the school run')."
    ),
    is_relevant=_needs_support,
    validate_value=non_empty_str,
)

DECLINE_REASON = SlotDefinition(
    name="decline_reason",
    description=(
        "A short description of why the employee isn't interested in moving sites "
        "(e.g. 'I walk to work now', 'partner's job'). Record whatever they volunteer; "
        "do not press for it."
    ),
    is_relevant=_declined,
    validate_value=non_empty_str,
)

INTERNAL_MOBILITY_SLOTS: list[SlotDefinition] = [
    OPEN_TO_TRANSFER,
    PREFERRED_SITE,
    MAX_COMMUTE_MINUTES,
    EARLIEST_AVAILABLE_DATE,
    SUPPORT_NEEDED,
    SUPPORT_DETAILS,
    DECLINE_REASON,
]
