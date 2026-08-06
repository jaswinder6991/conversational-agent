from __future__ import annotations

import logging
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, field_validator

from engine.state import ConversationState

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE = "en"
"""Language a conversation runs in when `context` doesn't say otherwise. Also
the one every workflow must provide an opening message for, so there is always
something to fall back to."""


def _always_relevant(_state: ConversationState) -> bool:
    return True


class SlotDefinition(BaseModel):
    """One piece of information a workflow needs. The engine never inspects
    `name` for special meaning — all branching is expressed through
    `is_relevant`, and all validation through `validate_value`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    """Extraction instruction shown to the LLM, e.g. 'the date the employee
    expects to return to work'."""

    is_relevant: Callable[[ConversationState], bool] = _always_relevant
    """Branch predicate, re-evaluated every turn. Return False to mark the slot
    NOT_APPLICABLE regardless of whether it has been answered."""

    validate_value: Callable[[Any], Any]
    """Raise ValidationFailure (or any exception) to reject a value; otherwise
    return the cleaned value to store.

    The exception's message is shown to the model on the next turn so it can
    explain the problem, so write it as something sayable — see
    `workflows/common.py`."""

    readback: bool = False
    """Have the agent repeat this value back once, before moving on.

    For values where a validator can prove the shape is right but not that the
    content is. A phone number that loses a digit fails a length check; one
    with two digits transposed passes everything and is simply the wrong
    number. No amount of validation catches that — a human confirming it does,
    which is why every real phone system reads digits back."""


class WorkflowDefinition(BaseModel):
    """A workflow is a typed Python object, not engine code. Adding one should
    never require changing anything under engine/."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    objective: str
    slots: list[SlotDefinition]

    opening_messages: dict[str, str]
    """Language code -> greeting template, formatted with `state.context` to
    produce the first agent message. `"en"` is required; anything else is
    optional and falls back to it.

    The greeting is the one thing the LLM does not write, so it is the one
    thing that has to be translated by hand rather than instructed. Every
    template for a workflow must use the same `{placeholders}` — a mismatch
    surfaces as a KeyError at conversation start, which is the right place for
    it to fail."""

    @field_validator("opening_messages")
    @classmethod
    def _require_default_language(cls, value: dict[str, str]) -> dict[str, str]:
        if DEFAULT_LANGUAGE not in value:
            raise ValueError(f"opening_messages must include a {DEFAULT_LANGUAGE!r} entry")
        return value

    def opening_message(self, context: dict[str, Any]) -> str:
        """The greeting for this conversation's language, filled from context."""
        language = context.get("language", DEFAULT_LANGUAGE)
        template = self.opening_messages.get(language)
        if template is None:
            logger.warning(
                "workflow %s has no %r greeting; falling back to %r. The LLM still "
                "replies in %r, so the first message will not match the rest.",
                self.name,
                language,
                DEFAULT_LANGUAGE,
                language,
            )
            template = self.opening_messages[DEFAULT_LANGUAGE]
        return template.format(**context)

    build_output: Callable[[ConversationState], BaseModel]
    """Returns the workflow's final structured output model, built purely from
    validated slot state. By convention the returned model must declare
    `conversation_summary: str` and `sentiment: Literal[...]` fields (with
    placeholder defaults) — FinalizationEngine fills those in from the LLM's
    FinalSynthesis after this is called, without re-deriving any other field."""

    def slot_map(self) -> dict[str, SlotDefinition]:
        return {slot.name: slot for slot in self.slots}
