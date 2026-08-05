from __future__ import annotations

from datetime import date

import pytest

from engine.schema import KnownSlot
from llm_providers.prompts import (
    build_extraction_system_prompt,
    build_final_system_prompt,
    build_reply_system_prompt,
)

_FILLED = KnownSlot(
    name="return_date",
    description="The date the employee expects to return.",
    value="2026-08-14",
    already_answered=True,
)
_DEFERRED = KnownSlot(
    name="medical_clearance",
    description="Whether the employee has clearance.",
    value=None,
    already_answered=False,
)


def test_open_slots_are_listed_in_both_prompts(tiny_workflow):
    reply = build_reply_system_prompt(tiny_workflow, tiny_workflow.slots, known_slots=[])
    extraction = build_extraction_system_prompt(tiny_workflow, tiny_workflow.slots, known_slots=[])

    for slot in tiny_workflow.slots:
        assert slot.name in reply
        assert slot.name in extraction


def test_reply_prompt_never_mentions_tools_or_schemas(tiny_workflow):
    """The reply call streams straight into TTS. Mentioning tools or JSON just
    invites the model to narrate a schema out loud."""
    reply = build_reply_system_prompt(tiny_workflow, tiny_workflow.slots, known_slots=[_FILLED])

    lowered = reply.lower()
    for forbidden in ("tool", "json", "schema", "slot_extractions", "resolution"):
        assert forbidden not in lowered
    assert "read aloud" in lowered


def test_reply_prompt_suppresses_markdown(tiny_workflow):
    """Regression from a live run: the model closed the conversation with a
    bulleted markdown summary, which a TTS engine reads out as punctuation."""
    reply = build_reply_system_prompt(tiny_workflow, tiny_workflow.slots, known_slots=[])
    assert "no markdown" in reply.lower()


def test_filled_slot_reaches_the_model_with_its_current_value(tiny_workflow):
    """The regression this exists for: `TurnEngine.apply_extractions` accepts
    revisions to FILLED slots, but the prompt used to list only OPEN ones — so
    the model was never told a revisable slot existed, and a user correcting an
    earlier answer (a delayed return date) was silently dropped.

    This asserts on the prompt itself rather than on engine behaviour, because
    a scripted fake returns whatever it was scripted with regardless of what it
    was asked — which is exactly why the engine-level test for delayed returns
    passed while the real path was broken."""
    extraction = build_extraction_system_prompt(
        tiny_workflow, tiny_workflow.slots, known_slots=[_FILLED]
    )

    assert "return_date" in extraction
    assert "2026-08-14" in extraction
    assert "corrects, revises, or volunteers a new value" in extraction


def test_deferred_slot_is_listed_as_unanswered_not_as_a_value(tiny_workflow):
    extraction = build_extraction_system_prompt(
        tiny_workflow, tiny_workflow.slots, known_slots=[_DEFERRED]
    )
    assert "medical_clearance: still unanswered, stop asking" in extraction


def test_extraction_prompt_requires_a_value_when_answered(tiny_workflow):
    """Small models omit `value` unless told plainly; the schema alone was not
    enough (see engine/schema.py::SlotExtraction)."""
    extraction = build_extraction_system_prompt(tiny_workflow, tiny_workflow.slots, known_slots=[])
    assert "you MUST also set value" in extraction
    assert "thrown away" in extraction


def test_known_slots_block_is_absent_when_nothing_is_known(tiny_workflow):
    extraction = build_extraction_system_prompt(tiny_workflow, tiny_workflow.slots, known_slots=[])
    assert "already have the following on file" not in extraction


@pytest.mark.parametrize("build", [build_reply_system_prompt, build_extraction_system_prompt])
def test_both_prompts_ground_relative_dates_in_today(build, tiny_workflow):
    """Regression from a live run: asked on 2026-08-05, "the 1st of September"
    came back as 2025-09-01 — a date in the past — because the model was never
    told what day it is, and anchored on its training data instead. That then
    made return_status meaningless.

    Both halves need it, not just the extraction: the reply call speaks stored
    dates back to the user and reasons about whether one is soon or late."""
    prompt = build(tiny_workflow, tiny_workflow.slots, known_slots=[], today=date(2026, 8, 5))
    assert "2026-08-05" in prompt
    assert "never one in the past" in prompt


@pytest.mark.parametrize("build", [build_reply_system_prompt, build_extraction_system_prompt])
def test_both_prompts_default_to_the_real_today(build, tiny_workflow):
    prompt = build(tiny_workflow, tiny_workflow.slots, known_slots=[])
    assert date.today().isoformat() in prompt


def test_reply_prompt_asks_for_the_conversation_language(tiny_workflow):
    prompt = build_reply_system_prompt(tiny_workflow, tiny_workflow.slots, language="es")
    assert "Speak Spanish" in prompt


def test_extraction_prompt_keeps_values_normalised_across_languages(tiny_workflow):
    """A Spanish conversation still stores ISO dates and real booleans. Only
    free text keeps the user's own words — translating an employee's account of
    why they need an accommodation would put words in their mouth on a record
    about them."""
    prompt = build_extraction_system_prompt(tiny_workflow, tiny_workflow.slots, language="es")
    assert "speaking Spanish" in prompt
    assert "an ISO date is an ISO date" in prompt
    assert "do not translate them" in prompt


def test_final_summary_is_written_for_the_operator_not_the_employee(tiny_workflow):
    """The conversation is in the employee's language; the summary is read by
    an ops team triaging a queue, so it is always English."""
    prompt = build_final_system_prompt(tiny_workflow)
    assert "Write the summary in English" in prompt


def test_an_unknown_language_code_is_passed_through_not_silently_englished(tiny_workflow):
    prompt = build_reply_system_prompt(tiny_workflow, tiny_workflow.slots, language="pt-BR")
    assert "Speak pt-BR" in prompt
