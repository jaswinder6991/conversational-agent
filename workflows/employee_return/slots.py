from __future__ import annotations

from datetime import date

from engine.state import ConversationState
from engine.workflow import SlotDefinition
from workflows.common import (
    bounded_int,
    date_within,
    non_empty_str,
    one_of,
    slot_date,
    slot_value,
    to_bool,
    to_phone,
)


def _accommodation_details_relevant(state: ConversationState) -> bool:
    return slot_value(state, "accommodation_needed") is True


def _return_is_overdue(state: ConversationState) -> bool:
    """The date they gave has already gone past.

    A past return date is not a bad answer to reject — it is the most useful
    thing anyone says on this call. Somebody who was due back last week and is
    still on the phone to an automated check-in is a case a human needs to see
    today, and asking why is how it gets a reason attached.

    This is why `RETURN_DATE` allows dates in the past at all. Validation
    decides whether a value is *readable*; the branch decides what it *means*.
    Conflating the two throws away the answer that matters most."""
    return_date = slot_date(state, "return_date")
    return return_date is not None and return_date < date.today()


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
        "again rather than treating it as a different question. A date in the past is a "
        "valid answer — record it as they said it."
    ),
    # Six months back, a year forward. The backward window exists so an overdue
    # return survives to be branched on (see `_return_is_overdue`); the forward
    # one catches a wrong year, where "the 1st of September" resolves twelve
    # months out and is otherwise perfectly well-formed.
    validate_value=date_within(days_before=183, days_after=365),
)

RETURN_DELAY_REASON = SlotDefinition(
    name="return_delay_reason",
    description=(
        "Why the employee has not returned by the date they gave, in their own words "
        "(e.g. 'still waiting on a physio referral'). Ask once, gently — they may be "
        "unwell or embarrassed. Take whatever they offer and move on."
    ),
    is_relevant=_return_is_overdue,
    validate_value=non_empty_str,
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

WEEKLY_HOURS = SlotDefinition(
    name="weekly_hours",
    description=(
        "How many hours a week the employee expects to work when they first come back, "
        "as a whole number. Full time here is 40. Someone returning on reduced hours "
        "usually says a number directly ('about twenty to start')."
    ),
    # Hangs off the accommodation branch rather than being asked of everyone:
    # reduced hours *is* the commonest accommodation, so this is a natural
    # follow-up to a yes and an intrusive question after a no. It also gives
    # `accommodation_needed` a second child, which is the branch shape the rest
    # of this workflow does not have.
    is_relevant=_accommodation_details_relevant,
    validate_value=bounded_int(1, 40, unit="hours"),
)

SHIFT_PREFERENCE = SlotDefinition(
    name="shift_preference",
    description=(
        "Which shift the employee would prefer on their return: morning, afternoon, "
        "night, or no_preference. Record one of exactly those four values. 'Whatever "
        "fits' or 'I don't mind' is no_preference, which is a real answer, not a "
        "missing one."
    ),
    validate_value=one_of(
        ["morning", "afternoon", "night", "no_preference"],
        synonyms={
            # English. Deliberately no bare "am"/"pm"/"day" — see `one_of`, the
            # tolerant pass matches whole words and those are words that turn up
            # inside sentences that mean nothing of the sort.
            "mornings": "morning",
            "early shift": "morning",
            "early": "morning",
            "first shift": "morning",
            "day shift": "morning",
            "daytime": "morning",
            "afternoons": "afternoon",
            "evening": "afternoon",
            "evenings": "afternoon",
            "late shift": "afternoon",
            "second shift": "afternoon",
            "nights": "night",
            "night shift": "night",
            "overnight": "night",
            "third shift": "night",
            "no preference": "no_preference",
            "any": "no_preference",
            "either": "no_preference",
            "flexible": "no_preference",
            "dont mind": "no_preference",
            "doesnt matter": "no_preference",
            # Spanish. `one_of` folds accents away before matching, so these
            # work whether or not the tilde survived transcription — over a
            # phone line it often does not.
            "manana": "morning",
            "mananas": "morning",
            "turno de manana": "morning",
            "tarde": "afternoon",
            "tardes": "afternoon",
            "turno de tarde": "afternoon",
            "noche": "night",
            "noches": "night",
            "turno de noche": "night",
            "nocturno": "night",
            "cualquiera": "no_preference",
            "me da igual": "no_preference",
            "indiferente": "no_preference",
            "sin preferencia": "no_preference",
        },
    ),
)

MANAGER_CALLBACK_REQUESTED = SlotDefinition(
    name="manager_callback_requested",
    description="Whether the employee wants their manager to call them back before their return.",
    validate_value=to_bool,
)

CALLBACK_NUMBER = SlotDefinition(
    name="callback_number",
    description=(
        "The phone number the employee's manager should call them on, as digits. "
        "Only ask once they've said they want a callback. If they say the number we "
        "already have is fine, ask them to say it anyway — we have no way to confirm "
        "which number that is from inside this conversation."
    ),
    is_relevant=lambda state: slot_value(state, "manager_callback_requested") is True,
    validate_value=to_phone(),
    # The one slot where passing validation proves nothing. A dropped digit
    # fails the length check; two digits transposed passes every check there is
    # and is simply somebody else's number.
    readback=True,
)

EMPLOYEE_RETURN_SLOTS: list[SlotDefinition] = [
    AVAILABILITY_CONFIRMED,
    RETURN_DATE,
    RETURN_DELAY_REASON,
    MEDICAL_CLEARANCE,
    ACCOMMODATION_NEEDED,
    ACCOMMODATION_DETAILS,
    WEEKLY_HOURS,
    SHIFT_PREFERENCE,
    MANAGER_CALLBACK_REQUESTED,
    CALLBACK_NUMBER,
]
"""Ten slots, but a conversation that goes smoothly asks about seven.

Three of them — the delay reason, the reduced hours, the callback number —
only open in response to something the employee said. That is what keeps a
richer record from turning into a longer call, and it is worth stating plainly
because the slot count is the number a reader sees and the median path is the
number a caller feels."""
