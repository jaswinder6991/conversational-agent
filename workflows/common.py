"""Helpers shared by workflow definitions.

These live here rather than in `engine/` on purpose. Coercing "yes" to `True`
is a decision about how *this organisation's* workflows read a human answer,
not a rule the platform imposes — a workflow is free to declare a slot whose
validator rejects everything these accept. `engine/` only knows that
`SlotDefinition.validate_value` is a callable that returns a cleaned value or
raises.
"""

from __future__ import annotations

from datetime import date
from typing import Any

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
    raise ValidationFailure(f"expected a yes/no value, got {value!r}")


def to_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip())
        except ValueError as exc:
            raise ValidationFailure(f"could not parse date from {value!r}") from exc
    raise ValidationFailure(f"expected a date, got {value!r}")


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
