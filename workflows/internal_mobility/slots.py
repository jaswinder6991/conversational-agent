from __future__ import annotations

from engine.state import ConversationState
from engine.workflow import SlotDefinition
from workflows.common import non_empty_str, slot_value, to_bool, to_date


def _interested(state: ConversationState) -> bool:
    return slot_value(state, "open_to_relocation") is True


def _declined(state: ConversationState) -> bool:
    """The inverse branch: only ask why once they've actually said no.

    Note this is `is False`, not `not _interested(...)`. An unanswered slot
    reads as None, and None must leave this closed — otherwise the agent asks
    someone why they're declining before they have declined anything."""
    return slot_value(state, "open_to_relocation") is False


def _needs_support(state: ConversationState) -> bool:
    return slot_value(state, "relocation_support_needed") is True


OPEN_TO_RELOCATION = SlotDefinition(
    name="open_to_relocation",
    description=(
        "Whether the employee is open in principle to relocating to the new office. "
        "'I'd consider it' or 'maybe, depending on the package' counts as yes — the "
        "details are captured separately."
    ),
    validate_value=to_bool,
)

EARLIEST_AVAILABLE_DATE = SlotDefinition(
    name="earliest_available_date",
    description=(
        "The earliest date the employee could realistically start at the new location, "
        "as an ISO date (YYYY-MM-DD). If they later revise it, extract the new date here "
        "again rather than treating it as a different question."
    ),
    is_relevant=_interested,
    validate_value=to_date,
)

RELOCATION_SUPPORT_NEEDED = SlotDefinition(
    name="relocation_support_needed",
    description=(
        "Whether the employee would need relocation support to make the move — moving "
        "costs, temporary housing, visa or schooling help."
    ),
    is_relevant=_interested,
    validate_value=to_bool,
)

SUPPORT_DETAILS = SlotDefinition(
    name="support_details",
    description=(
        "A short description of the relocation support the employee needs "
        "(e.g. 'help finding schools, and two months of temporary housing')."
    ),
    is_relevant=_needs_support,
    validate_value=non_empty_str,
)

DECLINE_REASON = SlotDefinition(
    name="decline_reason",
    description=(
        "A short description of why the employee isn't interested in relocating "
        "(e.g. 'family in the area', 'partner's job'). Record whatever they volunteer; "
        "do not press for it."
    ),
    is_relevant=_declined,
    validate_value=non_empty_str,
)

INTERNAL_MOBILITY_SLOTS: list[SlotDefinition] = [
    OPEN_TO_RELOCATION,
    EARLIEST_AVAILABLE_DATE,
    RELOCATION_SUPPORT_NEEDED,
    SUPPORT_DETAILS,
    DECLINE_REASON,
]
