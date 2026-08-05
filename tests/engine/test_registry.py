from __future__ import annotations

import pytest

from engine.registry import WorkflowRegistry


def _workflow(name: str):
    from pydantic import BaseModel

    class Output(BaseModel):
        conversation_summary: str = ""
        sentiment: str = "neutral"

    from engine.workflow import WorkflowDefinition

    return WorkflowDefinition(
        name=name,
        objective="test",
        slots=[],
        opening_messages={"en": "hi"},
        build_output=lambda state: Output(),
    )


def test_register_and_get_round_trip():
    registry = WorkflowRegistry()
    workflow = _workflow("alpha")
    registry.register(workflow)
    assert registry.get("alpha") is workflow
    assert registry.names() == ["alpha"]


def test_duplicate_registration_raises():
    registry = WorkflowRegistry()
    registry.register(_workflow("alpha"))
    with pytest.raises(ValueError):
        registry.register(_workflow("alpha"))


def test_unknown_workflow_raises_key_error():
    registry = WorkflowRegistry()
    with pytest.raises(KeyError):
        registry.get("does-not-exist")
