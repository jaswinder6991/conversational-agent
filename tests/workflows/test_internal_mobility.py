"""The second workflow, tested through the same engine as the first.

The point of these tests is not that internal mobility works — it is that the
engine needed no changes to run it. Every assertion below is about behaviour
`engine/turn.py` produces from a `WorkflowDefinition` it has never seen before:
branch predicates flipping in both directions, multi-slot answers, revision of
a filled slot, and an output model whose derivation rules are nothing like
`employee_return`'s.
"""

from __future__ import annotations

import pytest

from engine.events import EventType
from engine.finalize import FinalizationEngine
from engine.schema import FinalSynthesis, SlotExtraction
from engine.state import ConversationState, SlotStatus
from engine.turn import TurnEngine
from llm_providers.fake_provider import ScriptedFakeLLMProvider, TurnScript
from tests.workflows.conftest import msg
from workflows.internal_mobility.definition import INTERNAL_MOBILITY_WORKFLOW

TRANSCRIPT_SEED = [msg("agent", "Hi Priya, we're opening a new office in Lisbon.")]


@pytest.fixture
def workflow():
    return INTERNAL_MOBILITY_WORKFLOW


@pytest.fixture
def state(workflow):
    return ConversationState(
        workflow_name=workflow.name,
        context={
            "employee_name": "Priya",
            "current_location": "Berlin",
            "new_location": "Lisbon",
        },
    )


def _answer(slot_name, value):
    return SlotExtraction(slot_name=slot_name, value=value, resolution="answered")


def _unresolved(slot_name):
    return SlotExtraction(slot_name=slot_name, value=None, resolution="unresolved")


def _fake(*turns, summary="", sentiment="neutral"):
    return ScriptedFakeLLMProvider(
        turn_script=list(turns),
        final_synthesis=FinalSynthesis(conversation_summary=summary, sentiment=sentiment),
    )


async def _output(fake, state, workflow):
    return (await FinalizationEngine(llm=fake).finalize(state, workflow, TRANSCRIPT_SEED)).output


# --- The engine runs a workflow it has never seen -------------------------------


async def test_a_second_workflow_runs_on_the_unchanged_engine(workflow, state):
    """Interested employee, everything answered in one turn."""
    fake = _fake(
        TurnScript(
            agent_message="Wonderful — I'll pass that on.",
            extractions=[
                _answer("open_to_relocation", True),
                _answer("earliest_available_date", "2026-11-01"),
                _answer("relocation_support_needed", True),
                _answer("support_details", "help with schools and temporary housing"),
            ],
        ),
        summary="Priya is interested in Lisbon from November and needs schooling and housing help.",
        sentiment="positive",
    )
    outcome = await TurnEngine(llm=fake).handle_turn(
        state, workflow, TRANSCRIPT_SEED + [msg("user", "yes, from November, but I'd need help moving")]
    )

    assert outcome.is_complete is True
    # decline_reason never opened: they didn't decline.
    assert outcome.new_state.slots["decline_reason"].status == SlotStatus.NOT_APPLICABLE

    output = await _output(fake, outcome.new_state, workflow)
    assert output["mobility_status"] == "interested"
    assert output["current_location"] == "Berlin"
    assert output["target_location"] == "Lisbon"
    assert output["earliest_available_date"] == "2026-11-01"
    assert output["support_details"] == "help with schools and temporary housing"
    assert output["decline_reason"] is None
    assert output["recruiter_follow_up"] is True


# --- Branch predicates, in both directions --------------------------------------


async def test_declining_opens_the_inverse_branch_and_closes_the_interested_ones(workflow, state):
    """`decline_reason` opens on `open_to_relocation is False` — the opposite
    direction from every branch in the first workflow. The engine does not know
    the difference; it re-runs predicates and flips whatever moved."""
    fake = _fake(
        TurnScript(
            agent_message="Completely understood. Anything you'd like me to pass on?",
            extractions=[_answer("open_to_relocation", False)],
        ),
        TurnScript(
            agent_message="Thanks Priya, I'll note that.",
            extractions=[_answer("decline_reason", "partner's job is in Berlin")],
        ),
        summary="Priya declined; her partner's job keeps her in Berlin.",
        sentiment="neutral",
    )
    engine = TurnEngine(llm=fake)

    first = await engine.handle_turn(state, workflow, TRANSCRIPT_SEED + [msg("user", "no, not for me")])
    slots = first.new_state.slots
    assert slots["decline_reason"].status == SlotStatus.OPEN
    for closed in ("earliest_available_date", "relocation_support_needed", "support_details"):
        assert slots[closed].status == SlotStatus.NOT_APPLICABLE, closed
    assert first.is_complete is False

    second = await engine.handle_turn(
        first.new_state, workflow, TRANSCRIPT_SEED + [msg("user", "my partner's job is here")]
    )
    assert second.is_complete is True

    output = await _output(fake, second.new_state, workflow)
    assert output["mobility_status"] == "not_interested"
    assert output["decline_reason"] == "partner's job is in Berlin"
    # Declined *with* a reason: nothing for a human to chase.
    assert output["recruiter_follow_up"] is False


async def test_support_details_is_a_two_level_branch(workflow, state):
    """`support_details` depends on `relocation_support_needed`, which itself
    only opens once `open_to_relocation` is True — a chain the first workflow
    doesn't have."""
    fake = _fake(
        TurnScript(
            agent_message="Great. Would you need any help with the move?",
            extractions=[_answer("open_to_relocation", True)],
        ),
        TurnScript(
            agent_message="Good to know.",
            extractions=[
                _answer("relocation_support_needed", False),
                _answer("earliest_available_date", "2027-01-15"),
            ],
        ),
    )
    engine = TurnEngine(llm=fake)

    first = await engine.handle_turn(state, workflow, TRANSCRIPT_SEED + [msg("user", "yes, interested")])
    # Parent open, grandchild still closed — the chain has only advanced one link.
    assert first.new_state.slots["relocation_support_needed"].status == SlotStatus.OPEN
    assert first.new_state.slots["support_details"].status == SlotStatus.NOT_APPLICABLE

    second = await engine.handle_turn(
        first.new_state, workflow, TRANSCRIPT_SEED + [msg("user", "no help needed, mid-January")]
    )
    assert second.new_state.slots["support_details"].status == SlotStatus.NOT_APPLICABLE
    assert second.is_complete is True

    output = await _output(fake, second.new_state, workflow)
    assert output["relocation_support_needed"] is False
    assert output["support_details"] is None


async def test_changing_their_mind_reopens_the_other_branch(workflow, state):
    """Slots stay revisable, so a decline followed by a reversal has to flip the
    branches back. This is the case a node-graph framework handles badly and the
    reason the README gives for not using one."""
    fake = _fake(
        TurnScript(agent_message="No problem at all.", extractions=[_answer("open_to_relocation", False)]),
        TurnScript(
            agent_message="Oh, that's great news!",
            extractions=[
                _answer("open_to_relocation", True),
                _answer("earliest_available_date", "2026-12-01"),
                _answer("relocation_support_needed", False),
            ],
        ),
    )
    engine = TurnEngine(llm=fake)

    declined = await engine.handle_turn(state, workflow, TRANSCRIPT_SEED + [msg("user", "no thanks")])
    assert declined.new_state.slots["decline_reason"].status == SlotStatus.OPEN

    reversed_ = await engine.handle_turn(
        declined.new_state, workflow, TRANSCRIPT_SEED + [msg("user", "actually, I talked to my partner — yes")]
    )
    assert reversed_.new_state.slots["decline_reason"].status == SlotStatus.NOT_APPLICABLE
    assert reversed_.is_complete is True

    output = await _output(fake, reversed_.new_state, workflow)
    assert output["mobility_status"] == "interested"
    assert output["decline_reason"] is None


# --- Output derivation is this workflow's own ------------------------------------


async def test_an_unanswered_interest_question_is_unknown_not_a_no(workflow, state):
    """Same principle as the first workflow's deferred accommodation, different
    rule: a deferred `open_to_relocation` must not be filed as a decline, and it
    must reach a human."""
    fake = _fake(
        *[
            TurnScript(agent_message="Sorry, was that a yes?", extractions=[_unresolved("open_to_relocation")])
            for _ in range(3)
        ]
    )
    engine = TurnEngine(llm=fake, max_attempts_per_slot=3)

    current = state
    for _ in range(3):
        outcome = await engine.handle_turn(current, workflow, TRANSCRIPT_SEED + [msg("user", "hmm")])
        current = outcome.new_state

    assert current.slots["open_to_relocation"].status == SlotStatus.DEFERRED
    assert outcome.is_complete is True

    output = await _output(fake, current, workflow)
    assert output["mobility_status"] == "unknown"
    assert output["recruiter_follow_up"] is True


async def test_declining_without_a_reason_still_reaches_a_recruiter(workflow, state):
    fake = _fake(
        TurnScript(
            agent_message="Understood, thanks Priya.",
            extractions=[_answer("open_to_relocation", False), SlotExtraction(
                slot_name="decline_reason", value=None, resolution="refused"
            )],
        )
    )
    outcome = await TurnEngine(llm=fake).handle_turn(
        state, workflow, TRANSCRIPT_SEED + [msg("user", "no, and I'd rather not say why")]
    )

    assert outcome.new_state.slots["decline_reason"].status == SlotStatus.REFUSED
    refused = {e.slot_name for e in outcome.events if e.event_type == EventType.SLOT_REFUSED}
    assert refused == {"decline_reason"}

    output = await _output(fake, outcome.new_state, workflow)
    assert output["mobility_status"] == "not_interested"
    assert output["decline_reason"] is None
    assert output["recruiter_follow_up"] is True


# --- The platform claim, asserted -----------------------------------------------


def test_both_workflows_are_registered_and_independent():
    """Registration is a side effect of import, so this is what proves the
    wiring works at all: importing a definition module is the whole install
    step. `tests/engine/test_registry.py` covers the registry mechanism with
    synthetic workflows; this covers the real ones reaching it."""
    from engine.registry import registry
    import workflows.employee_return.definition as employee_return
    import workflows.internal_mobility.definition as internal_mobility

    names = set(registry.names())
    assert {"employee_return_v1", "internal_mobility_v1"} <= names

    first = registry.get("employee_return_v1")
    second = registry.get("internal_mobility_v1")
    assert first is employee_return.EMPLOYEE_RETURN_WORKFLOW
    assert second is internal_mobility.INTERNAL_MOBILITY_WORKFLOW
    assert not ({s.name for s in first.slots} & {s.name for s in second.slots})
    assert first.build_output is not second.build_output
