from __future__ import annotations

import pytest
from pydantic import BaseModel

from engine.exceptions import ValidationFailure
from engine.state import ConversationState, SlotStatus
from engine.workflow import SlotDefinition, WorkflowDefinition


class ToyOutput(BaseModel):
    confirmed: bool | None
    detail: str | None
    conversation_summary: str = ""
    sentiment: str = "neutral"


def _bool_validator(value):
    if isinstance(value, bool):
        return value
    raise ValidationFailure(f"expected bool, got {value!r}")


def _str_validator(value):
    text = str(value).strip()
    if not text:
        raise ValidationFailure("expected non-empty string")
    return text


def _detail_relevant(state: ConversationState) -> bool:
    slot = state.slots.get("confirmed")
    return bool(slot and slot.status == SlotStatus.FILLED and slot.value is True)


def _build_toy_output(state: ConversationState) -> ToyOutput:
    confirmed = state.slots.get("confirmed")
    detail = state.slots.get("detail")
    return ToyOutput(
        confirmed=confirmed.value if confirmed and confirmed.status == SlotStatus.FILLED else None,
        detail=detail.value if detail and detail.status == SlotStatus.FILLED else None,
    )


@pytest.fixture
def toy_workflow() -> WorkflowDefinition:
    """Two slots: `confirmed` (always relevant) and `detail` (relevant only
    once confirmed is True) — enough to exercise branching without pulling in
    the real Employee Return workflow."""
    return WorkflowDefinition(
        name="toy",
        objective="test workflow",
        slots=[
            SlotDefinition(name="confirmed", description="confirmed?", validate_value=_bool_validator),
            SlotDefinition(
                name="detail",
                description="detail",
                is_relevant=_detail_relevant,
                validate_value=_str_validator,
            ),
        ],
        opening_messages={"en": "Hello {who}"},
        build_output=_build_toy_output,
    )


@pytest.fixture
def new_state(toy_workflow: WorkflowDefinition) -> ConversationState:
    return ConversationState(workflow_name=toy_workflow.name, context={"who": "there"})
