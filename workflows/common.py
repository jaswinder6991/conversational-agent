"""Helpers shared by workflow definitions.

These live here rather than in `engine/` on purpose. Coercing "yes" to `True`
is a decision about how *this organisation's* workflows read a human answer,
not a rule the platform imposes — a workflow is free to declare a slot whose
validator rejects everything these accept. `engine/` only knows that
`SlotDefinition.validate_value` is a callable that returns a cleaned value or
raises.

**Every message passed to `ValidationFailure` here is written to be said out
loud.** A rejection is fed back into the next turn's prompt (see
`TurnEngine._mark_unresolved` and `prompts._open_slots_block`) so the agent can
explain what was wrong instead of asking the identical question again. "that
date has already gone past" is usable; "value < today" is not.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, timedelta
from typing import Any, Callable, Iterable, Mapping

from engine.exceptions import ValidationFailure
from engine.state import ConversationState, SlotStatus

_TRUE_WORDS = {"yes", "true", "y", "1", "sí", "si", "s"}
_FALSE_WORDS = {"no", "false", "n", "0"}


def to_bool(value: Any) -> bool:
    """Yes/no answers.

    The extraction tool schema asks for a real boolean and models usually send
    one, so the string branch is a fallback. It carries the Spanish words too:
    a model answering in Spanish sometimes echoes the user's "sí" rather than
    normalising it, and rejecting that would defer a slot the employee clearly
    answered."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_WORDS:
            return True
        if lowered in _FALSE_WORDS:
            return False
    # Models put whole answers into yes/no slots — asked whether someone needs
    # help moving, reporting "Travel pass and later start time" rather than
    # `true`.
    #
    # Two models read this sentence and only one of them can act on it. The
    # extraction model can fix the value; the reply model cannot, and it is the
    # one that has to open its mouth next. An earlier version said "record just
    # whether it was a yes or a no", which is an instruction to an extractor —
    # the reply model found nothing it could say to a human in it and moved on
    # to the next question, leaving the slot open and the answer lost. So this
    # is phrased as the question to ask, per the note at the top of this module.
    raise ValidationFailure(
        f"they described {value!r} rather than answering the yes/no part, so ask "
        "them to confirm it — something like 'so that's a yes, you do need that?'"
    )


def to_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip())
        except ValueError as exc:
            raise ValidationFailure(f"could not parse date from {value!r}") from exc
    raise ValidationFailure(f"expected a date, got {value!r}")


def date_within(days_before: int = 0, days_after: int = 365) -> Callable[[Any], date]:
    """A date, bounded to a window around today.

    Bounds are deliberately loose. A validator is a contract with the *model*,
    not with the employee: its job is to catch a hallucinated year or a
    misheard number, not to argue with someone about their own plans. Anything
    a human could plausibly mean has to get through, because the only thing on
    the other side of a rejection is the same question asked again, and the
    slot is `DEFERRED` after three of those.

    `days_before` is what makes a *past* date expressible. Where a past date is
    meaningful rather than wrong — an employee whose return date has already
    gone by — allow it here and branch on it with `is_relevant`, rather than
    rejecting an answer that is the most informative thing they could have
    said."""

    def validate(value: Any) -> date:
        parsed = to_date(value)
        now = date.today()
        earliest = now - timedelta(days=days_before)
        latest = now + timedelta(days=days_after)
        if parsed < earliest:
            raise ValidationFailure(
                f"{parsed.isoformat()} is further back than {earliest.isoformat()} — "
                "that is too far in the past to be the date they meant, so it is "
                "probably a mishearing or the wrong year"
            )
        if parsed > latest:
            raise ValidationFailure(
                f"{parsed.isoformat()} is beyond {latest.isoformat()} — that is "
                "further ahead than this conversation plans for, so it is probably "
                "a mishearing or the wrong year"
            )
        return parsed

    return validate


def bounded_int(low: int, high: int, *, unit: str = "") -> Callable[[Any], int]:
    """A whole number inside an inclusive range.

    Numbers are the single most fragile thing on a voice call: speech-to-text
    turns "twenty" into 20, 2020 and "twenty-two" depending on the line, and
    nothing downstream can tell a plausible wrong number from a right one. A
    range check is the cheapest thing that catches the implausible ones.

    Floats are accepted and truncated only when they are already whole — 20.0
    is what a JSON schema produces for a number field, but 20.5 means the model
    is reporting something this slot cannot hold."""
    suffix = f" {unit}" if unit else ""

    def validate(value: Any) -> int:
        if isinstance(value, bool):
            # bool is an int subclass in Python; True would silently become 1.
            raise ValidationFailure(f"expected a number{suffix}, got a yes/no answer")
        if isinstance(value, str):
            try:
                value = float(value.strip())
            except ValueError:
                raise ValidationFailure(
                    f"could not read a number{suffix} from {value!r}"
                ) from None
        if isinstance(value, float):
            if not value.is_integer():
                raise ValidationFailure(
                    f"{value} is not a whole number{suffix}"
                )
            value = int(value)
        if not isinstance(value, int):
            raise ValidationFailure(f"expected a number{suffix}, got {value!r}")
        if not low <= value <= high:
            raise ValidationFailure(
                f"{value}{suffix} is outside the range this question covers "
                f"({low}–{high}{suffix}) — check it was heard correctly"
            )
        return value

    return validate


def _fold(text: str) -> str:
    """Lowercase, strip accents, collapse punctuation and whitespace.

    So "Sant Cugat", "sant cugat" and "Sant-Cugat" are one key, and a Spanish
    speaker's "mañanas" matches whether or not the tilde survived transcription
    — which, over a phone line, it frequently does not."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", stripped.lower()).strip()


def _contains_phrase(words: list[str], phrase: list[str]) -> bool:
    """Whether `phrase` appears in `words` as consecutive whole words."""
    if not phrase or len(phrase) > len(words):
        return False
    return any(
        words[start : start + len(phrase)] == phrase
        for start in range(len(words) - len(phrase) + 1)
    )


def one_of(
    choices: Iterable[str],
    synonyms: Mapping[str, str] | None = None,
) -> Callable[[Any], str]:
    """A value from a closed vocabulary, normalised to its canonical spelling.

    This is the validator that earns its keep against an LLM. Where a date or a
    number comes back malformed when it comes back wrong, a closed-vocabulary
    answer comes back *plausible* — a model asked which of four offices someone
    picked will happily invent a fifth that sounds like a real office, and
    nothing downstream can tell. Membership is the only check that catches it.

    `synonyms` maps the things people actually say onto those canonical values,
    in both languages the workflows support. Without it the model is forced to
    guess at a mapping it was never shown, and a rejected "mornings" is a
    rejection of a perfectly clear answer.

    Rejection lists the real options, so the agent's next turn can offer them."""
    canonical = list(choices)
    lookup = {_fold(choice): choice for choice in canonical}
    for spoken, target in (synonyms or {}).items():
        if target not in canonical:
            raise ValueError(f"synonym {spoken!r} maps to unknown choice {target!r}")
        lookup[_fold(spoken)] = target

    def validate(value: Any) -> str:
        key = _fold(value)
        if not key:
            raise ValidationFailure("expected one of a fixed set of options, got nothing")
        if key in lookup:
            return lookup[key]
        # One tolerant pass before giving up: a model often returns the right
        # option wrapped in a sentence ("the Poblenou site", "mornings please").
        #
        # Whole words, not substrings: substring matching reads "monday" as
        # the "day" shift and "clearly" as "early". A validator that invents an
        # answer out of an unrelated word is worse than one that rejects, since
        # an invented value is never asked about again. Two matching options
        # also reject — the point of this validator is to refuse to guess.
        words = key.split()
        hits = {
            choice
            for folded, choice in lookup.items()
            if folded and _contains_phrase(words, folded.split())
        }
        if len(hits) == 1:
            return hits.pop()
        raise ValidationFailure(
            f"{value!r} is not one of the available options — they are: "
            + ", ".join(canonical)
        )

    return validate


_PHONE_DIGITS = re.compile(r"[^\d+]")
_DOUBLE = re.compile(r"\bdouble\s+(\d)", re.IGNORECASE)
_TRIPLE = re.compile(r"\btriple\s+(\d)", re.IGNORECASE)


def to_phone(min_digits: int = 9, max_digits: int = 15) -> Callable[[Any], str]:
    """A phone number, normalised to digits with an optional leading `+`.

    Spoken numbers are where transcription fails quietly. "Double four" becomes
    "44" on a good line and "double four" on a bad one; a dropped digit leaves
    something that still looks exactly like a phone number. A length check
    catches the dropped digit. Nothing catches a transposition, which is why
    the slot holding this sets `readback=True` and the agent says it back —
    see `SlotDefinition.readback`.

    `max_digits` is E.164's ceiling. `min_digits` is deliberately below every
    real national length, because rejecting a valid number is worse than
    storing an odd one — a human reads this before dialling it."""

    def validate(value: Any) -> str:
        text = str(value).strip()
        # "Double four" survives transcription as words more often than as 44,
        # and stripping non-digits blind would turn it into a single 4 — a
        # dropped digit created by the cleaning step rather than caught by it.
        text = _DOUBLE.sub(lambda m: m.group(1) * 2, text)
        text = _TRIPLE.sub(lambda m: m.group(1) * 3, text)
        cleaned = _PHONE_DIGITS.sub("", text)
        plus = cleaned.startswith("+")
        digits = cleaned.lstrip("+").replace("+", "")
        if not digits.isdigit():
            raise ValidationFailure(f"{value!r} does not look like a phone number")
        if len(digits) < min_digits:
            raise ValidationFailure(
                f"{value!r} is only {len(digits)} digits — a phone number needs at "
                f"least {min_digits}, so a digit was probably missed"
            )
        if len(digits) > max_digits:
            raise ValidationFailure(
                f"{value!r} is {len(digits)} digits — longer than any phone number, "
                "so something extra was probably picked up"
            )
        return ("+" if plus else "") + digits

    return validate


def non_empty_str(value: Any) -> str:
    text = str(value).strip()
    if not text:
        raise ValidationFailure("expected a non-empty description")
    return text


def slot_value(state: ConversationState, slot_name: str) -> Any | None:
    """The validated value of a slot, or None if it never got a clear answer.

    Anything not `FILLED` reads as None — deferred, refused and not-applicable
    alike. Output builders are expected to keep that None rather than coerce it
    to a default, so "we don't know" stays distinguishable from "they said
    no"."""
    slot = state.slots.get(slot_name)
    if slot is None or slot.status != SlotStatus.FILLED:
        return None
    return slot.value


def slot_date(state: ConversationState, slot_name: str) -> date | None:
    """A date slot's value as a `date`, whether or not it has been round-tripped.

    `SlotState.value` is `Any` and lands in a JSONB column, so a `date` written
    this turn comes back as the string `"2026-09-15"` on the next request.
    Comparing that to `date.today()` raises in one place and silently returns
    the wrong answer in another — `isinstance(value, date)` is simply False for
    the string, so a branch predicate keyed on "has this date passed" would be
    permanently closed for every conversation loaded from the database, and
    only ever work in the turn that filled it.

    Anything unparseable reads as None rather than raising: this runs inside
    branch predicates and output builders, where a crash takes down a
    conversation that is otherwise fine."""
    value = slot_value(state, slot_name)
    if value is None or isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None
