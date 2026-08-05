from __future__ import annotations

import pytest

from engine.finalize import FinalizationEngine
from engine.state import ConversationState, Message
from engine.turn import TurnEngine
from workflows.employee_return.definition import EMPLOYEE_RETURN_WORKFLOW


def msg(role, content):
    return Message(role=role, content=content)


@pytest.fixture
def workflow():
    return EMPLOYEE_RETURN_WORKFLOW


@pytest.fixture
def initial_state(workflow):
    return ConversationState(
        workflow_name=workflow.name,
        context={"employee_name": "David", "expected_return_date": "2026-08-14"},
    )


def make_engine(fake_llm, max_attempts_per_slot=3):
    return TurnEngine(llm=fake_llm, max_attempts_per_slot=max_attempts_per_slot)


def make_finalizer(fake_llm):
    return FinalizationEngine(llm=fake_llm)
