from __future__ import annotations

from datetime import date, timedelta

import pytest

from engine.finalize import FinalizationEngine
from engine.state import ConversationState, Message
from engine.turn import TurnEngine
from workflows.employee_return.definition import EMPLOYEE_RETURN_WORKFLOW

# Dates relative to today, not literals.
#
# Several slots are now validated against a window around today and one branch
# opens on "this date has already passed", so a hardcoded date is a test that
# passes until the calendar catches up with it and then fails for a reason
# having nothing to do with the code.
SCHEDULED_RETURN = (date.today() + timedelta(days=21)).isoformat()
REVISED_RETURN = (date.today() + timedelta(days=35)).isoformat()
OVERDUE_RETURN = (date.today() - timedelta(days=9)).isoformat()
IMMINENT_RETURN = (date.today() + timedelta(days=5)).isoformat()


def msg(role, content):
    return Message(role=role, content=content)


@pytest.fixture
def workflow():
    return EMPLOYEE_RETURN_WORKFLOW


@pytest.fixture
def initial_state(workflow):
    return ConversationState(
        workflow_name=workflow.name,
        context={"employee_name": "David", "expected_return_date": SCHEDULED_RETURN},
    )


def make_engine(fake_llm, max_attempts_per_slot=3):
    return TurnEngine(llm=fake_llm, max_attempts_per_slot=max_attempts_per_slot)


def make_finalizer(fake_llm):
    return FinalizationEngine(llm=fake_llm)
