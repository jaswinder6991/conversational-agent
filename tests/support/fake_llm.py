from __future__ import annotations

from engine.schema import FinalSynthesis, SlotExtraction
from engine.state import Message
from engine.workflow import SlotDefinition
from llm_providers.fake_provider import ScriptedFakeLLMProvider, TurnScript


def _last_user_message(transcript: list[Message]) -> str | None:
    for message in reversed(transcript):
        if message.role == "user":
            return message.content
    return None


def _answer_first_open_slot(transcript: list[Message], open_slots: list[SlotDefinition]) -> TurnScript:
    """Deliberately the dumbest thing that works: take the raw user text and
    hand it straight to the target slot's own validator. No yes/no word tables,
    no date regex, no refusal phrases — HTTP-level tests supply values that
    already validate, and anything cleverer would just be a second conversation
    engine living in the test suite."""
    if not open_slots:
        return TurnScript(agent_message="Thanks, that's everything!")

    target = open_slots[0]
    raw = _last_user_message(transcript)
    if raw is None:
        return TurnScript(agent_message=target.description)

    # Validate only to decide answered-vs-unresolved; the value reported is the
    # raw string, exactly as a real provider would send it over JSON. Reporting
    # the *validated* object instead would let a `date` through here that no
    # real LLM could ever produce, and the engine re-validates anyway.
    try:
        target.validate_value(raw.strip())
    except Exception:
        return TurnScript(
            agent_message=f"Sorry, I didn't catch that. {target.description}",
            extractions=[SlotExtraction(slot_name=target.name, value=None, resolution="unresolved")],
        )

    return TurnScript(
        agent_message="Got it. Anything else?",
        extractions=[SlotExtraction(slot_name=target.name, value=raw.strip(), resolution="answered")],
    )


def slot_answering_provider() -> ScriptedFakeLLMProvider:
    """Drives full end-to-end HTTP conversations deterministically: answers one
    open slot per turn, in workflow declaration order."""
    return ScriptedFakeLLMProvider(
        turn_factory=_answer_first_open_slot,
        final_synthesis=FinalSynthesis(
            conversation_summary="Check-in completed.", sentiment="neutral"
        ),
    )
