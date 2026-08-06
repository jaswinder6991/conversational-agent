"""Unit tests for the shared validators.

Each one is a different *kind* of check, and they fail in different ways, which
is the reason there is more than one of them:

  - a date can be well-formed and still be the wrong year
  - a number is never malformed, only implausible
  - a closed-vocabulary answer comes back looking exactly like a real answer
  - a phone number can lose a digit and still look like a phone number

The rejection message matters as much as the rejection. It is fed back into the
next turn's prompt for the agent to relay, so a message that only makes sense to
a programmer is a bug — hence the assertions on what the messages say.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from engine.exceptions import ValidationFailure
from workflows.common import (
    bounded_int,
    date_within,
    one_of,
    slot_date,
    to_bool,
    to_date,
    to_phone,
)
from engine.state import ConversationState, SlotState, SlotStatus


# --- dates ----------------------------------------------------------------------


def test_a_date_inside_the_window_is_returned_as_a_date():
    validate = date_within(days_before=30, days_after=365)
    target = date.today() + timedelta(days=40)
    assert validate(target.isoformat()) == target


def test_a_past_date_is_allowed_when_the_slot_asks_for_it():
    """The employee-return slot needs this: an overdue return is a fact to
    branch on, not an error to reject."""
    validate = date_within(days_before=183, days_after=365)
    target = date.today() - timedelta(days=10)
    assert validate(target.isoformat()) == target


def test_a_past_date_is_rejected_when_the_slot_does_not():
    """The mobility slot's window starts today: nobody can start last March."""
    validate = date_within(days_before=0, days_after=365)
    with pytest.raises(ValidationFailure) as exc:
        validate((date.today() - timedelta(days=1)).isoformat())
    assert "past" in str(exc.value)


def test_a_wrong_year_is_caught_by_the_forward_bound():
    """The failure this bound is really for: a model resolving "the 1st of
    September" against its training data rather than today, and producing a
    date a year out that is otherwise perfectly well-formed."""
    validate = date_within(days_before=0, days_after=365)
    with pytest.raises(ValidationFailure):
        validate((date.today() + timedelta(days=400)).isoformat())


def test_an_unparseable_date_says_so():
    with pytest.raises(ValidationFailure) as exc:
        to_date("next Tuesday")
    assert "could not parse" in str(exc.value)


def test_slot_date_reads_a_date_back_through_a_json_round_trip():
    """`SlotState.value` is `Any` in a JSONB column, so a date written this turn
    is a string on the next request. Branch predicates keyed on "has this date
    passed" were permanently false for any conversation loaded from the
    database until this existed."""
    state = ConversationState(workflow_name="w")
    state.slots["d"] = SlotState(name="d", status=SlotStatus.FILLED, value="2026-09-15")
    assert slot_date(state, "d") == date(2026, 9, 15)


def test_slot_date_returns_none_rather_than_raising_on_junk():
    state = ConversationState(workflow_name="w")
    state.slots["d"] = SlotState(name="d", status=SlotStatus.FILLED, value="soon")
    assert slot_date(state, "d") is None


# --- numbers --------------------------------------------------------------------


def test_a_number_in_range_is_returned_as_an_int():
    assert bounded_int(1, 40)(20) == 20
    assert bounded_int(1, 40)("20") == 20
    # JSON has one number type, so a schema asking for a number yields 20.0.
    assert bounded_int(1, 40)(20.0) == 20


def test_an_out_of_range_number_names_the_range_it_missed():
    with pytest.raises(ValidationFailure) as exc:
        bounded_int(1, 40, unit="hours")(400)
    message = str(exc.value)
    assert "400" in message and "1–40" in message


def test_a_yes_is_not_a_number():
    """bool is an int subclass in Python, so True would otherwise be recorded
    as one hour a week."""
    with pytest.raises(ValidationFailure):
        bounded_int(1, 40)(True)


def test_a_fractional_number_is_rejected_not_truncated():
    with pytest.raises(ValidationFailure):
        bounded_int(1, 40)(20.5)


# --- closed vocabularies ---------------------------------------------------------

_SHIFT = one_of(
    ["morning", "afternoon", "night", "no_preference"],
    synonyms={"mornings": "morning", "nights": "night", "mananas": "morning"},
)


def test_a_canonical_value_passes_through():
    assert _SHIFT("morning") == "morning"


def test_a_synonym_is_normalised_to_its_canonical_value():
    assert _SHIFT("mornings") == "morning"
    assert _SHIFT("NIGHTS") == "night"


def test_accents_are_folded_so_a_lost_tilde_still_matches():
    """Spanish over a phone line loses accents more often than it keeps them."""
    assert _SHIFT("mañanas") == "morning"


def test_an_option_wrapped_in_a_sentence_is_still_found():
    assert _SHIFT("mornings, please") == "morning"


def test_an_invented_option_is_rejected_and_the_real_ones_are_listed():
    """The failure mode this validator exists for. A wrong date arrives
    malformed; a wrong option arrives looking exactly like a right one, so
    membership is the only thing that catches it — and the message has to name
    the real options, because the agent's next turn will offer them."""
    with pytest.raises(ValidationFailure) as exc:
        _SHIFT("weekends")
    message = str(exc.value)
    assert "morning" in message and "afternoon" in message


def test_an_ambiguous_sentence_is_rejected_rather_than_guessed():
    with pytest.raises(ValidationFailure):
        _SHIFT("mornings or nights, either is fine")


def test_matching_is_by_whole_word_not_substring():
    """"Monday" contains "day" and "clearly" contains "early". A validator that
    invents an answer out of an unrelated word is worse than one that rejects,
    because an invented value is never asked about again."""
    day_shift = one_of(["morning", "night"], synonyms={"day shift": "morning"})
    with pytest.raises(ValidationFailure):
        day_shift("monday works for me")


def test_a_synonym_pointing_at_a_missing_choice_fails_at_import_time():
    """A typo in a workflow's synonym table should break the module that
    declares it, not silently narrow what the agent will accept."""
    with pytest.raises(ValueError):
        one_of(["morning"], synonyms={"evenings": "afternoon"})


# --- phone numbers ---------------------------------------------------------------


def test_a_phone_number_is_normalised_to_digits():
    assert to_phone()("+34 600 123 456") == "+34600123456"
    assert to_phone()("0770-090-0461") == "07700900461"


def test_spoken_doubles_become_digits_rather_than_being_stripped():
    """Stripping non-digits blind would turn "double 4" into a single 4 — a
    dropped digit created by the cleaning step rather than caught by it."""
    assert to_phone()("07 double 7 00 9004 61") == "077700900461"


def test_a_short_number_is_rejected_as_a_probable_dropped_digit():
    with pytest.raises(ValidationFailure) as exc:
        to_phone(min_digits=9)("600 123")
    assert "digit" in str(exc.value)


def test_an_over_long_number_is_rejected():
    with pytest.raises(ValidationFailure):
        to_phone()("1234567890123456789")


# --- booleans --------------------------------------------------------------------


def test_spanish_yes_is_true():
    assert to_bool("sí") is True
    assert to_bool("si") is True
