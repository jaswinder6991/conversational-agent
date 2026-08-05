from __future__ import annotations

from engine.state import ConversationState
from engine.workflow import SlotDefinition
from workflows.common import non_empty_str, slot_value, to_bool, to_date


def _accommodation_details_relevant(state: ConversationState) -> bool:
    return slot_value(state, "accommodation_needed") is True


AVAILABILITY_CONFIRMED = SlotDefinition(
    name="availability_confirmed",
    description="Whether the employee confirms they are available/on track to return to work.",
    validate_value=to_bool,
)

RETURN_DATE = SlotDefinition(
    name="return_date",
    description=(
        "The date the employee expects to return to work, as an ISO date (YYYY-MM-DD). "
        "If the employee later revises this date (e.g. a delay), extract the new date here "
        "again rather than treating it as a different question."
    ),
    validate_value=to_date,
)

MEDICAL_CLEARANCE = SlotDefinition(
    name="medical_clearance",
    description="Whether the employee has received medical clearance to return to work.",
    validate_value=to_bool,
)

ACCOMMODATION_NEEDED = SlotDefinition(
    name="accommodation_needed",
    description="Whether the employee needs any workplace accommodation upon return.",
    validate_value=to_bool,
)

ACCOMMODATION_DETAILS = SlotDefinition(
    name="accommodation_details",
    description="A short description of the accommodation the employee needs (e.g. 'avoid prolonged standing').",
    is_relevant=_accommodation_details_relevant,
    validate_value=non_empty_str,
)

MANAGER_CALLBACK_REQUESTED = SlotDefinition(
    name="manager_callback_requested",
    description="Whether the employee wants their manager to call them back before their return.",
    validate_value=to_bool,
)

EMPLOYEE_RETURN_SLOTS: list[SlotDefinition] = [
    AVAILABILITY_CONFIRMED,
    RETURN_DATE,
    MEDICAL_CLEARANCE,
    ACCOMMODATION_NEEDED,
    ACCOMMODATION_DETAILS,
    MANAGER_CALLBACK_REQUESTED,
]
