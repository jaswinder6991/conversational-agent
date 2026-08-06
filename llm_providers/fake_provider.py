from __future__ import annotations

from collections.abc import Callable
from typing import AsyncIterator

from engine.exceptions import LLMFailure
from engine.knowledge import Passage
from engine.schema import FinalSynthesis, KnownSlot, SlotExtraction, SlotExtractions
from engine.state import Message
from engine.workflow import SlotDefinition, WorkflowDefinition


class TurnScript:
    """One scripted turn: what to say, and what to extract.

    Mirrors the two calls a real provider makes (see LLMProvider) rather than
    pretending they are one. Either half can be scripted to fail independently,
    which matters because they fail differently: a failed reply kills the turn,
    a failed extraction only stalls slot progress."""

    def __init__(
        self,
        agent_message: str = "Go on?",
        extractions: list[SlotExtraction] | None = None,
        reply_error: LLMFailure | None = None,
        extraction_error: LLMFailure | None = None,
        language: str | None = None,
    ) -> None:
        self.agent_message = agent_message
        self.extractions = list(extractions or [])
        # A scripted language switch: what a real model reports when the user
        # starts speaking another one. None means "unchanged", the usual case.
        self.language = language
        self.reply_error = reply_error
        self.extraction_error = extraction_error


TurnFactory = Callable[[list[Message], list[SlotDefinition]], TurnScript]


class ScriptedFakeLLMProvider:
    """Deterministic LLMProvider for tests — no network. Scripted turns are
    consumed in order; a callable factory can be used instead when a test needs
    to react to what's actually in the transcript."""

    def __init__(
        self,
        turn_script: list[TurnScript] | None = None,
        final_synthesis: FinalSynthesis | LLMFailure | None = None,
        turn_factory: TurnFactory | None = None,
    ) -> None:
        self._turn_script = list(turn_script or [])
        self._turn_factory = turn_factory
        self._final_synthesis = final_synthesis or FinalSynthesis(
            conversation_summary="Conversation completed.", sentiment="neutral"
        )
        self.calls: list[dict] = []
        # stream_reply and extract_slots are two calls against the *same* turn,
        # so each keeps its own cursor into the shared script rather than the
        # two of them sharing a "consumed" flag. The engine dispatches them
        # concurrently and may abandon one (a failed reply cancels the
        # in-flight extraction), so nothing here may depend on both halves
        # running, or on the order they run in.
        self._cursors: dict[str, int] = {"stream_reply": 0, "extract_slots": 0}

    def _turn_for(
        self, method: str, transcript: list[Message], open_slots: list[SlotDefinition]
    ) -> TurnScript:
        if self._turn_factory is not None:
            # Must be a pure function of the transcript — it is called once per
            # half of the turn.
            return self._turn_factory(transcript, open_slots)

        index = self._cursors[method]
        self._cursors[method] = index + 1
        try:
            turn = self._turn_script[index]
        except IndexError:
            raise LLMFailure("ScriptedFakeLLMProvider ran out of scripted turns") from None

        if method == "stream_reply" and turn.reply_error is not None:
            # A failed reply makes the engine cancel the in-flight extraction,
            # which may not have started — so its cursor would never advance and
            # the two would drift apart, silently replaying this turn's script
            # against the next turn. Keep them aligned explicitly.
            self._cursors["extract_slots"] = max(self._cursors["extract_slots"], index + 1)
        return turn

    async def stream_reply(
        self,
        *,
        transcript: list[Message],
        open_slots: list[SlotDefinition],
        known_slots: list[KnownSlot] | None = None,
        clarifications: dict[str, str] | None = None,
        pending_confirmation: dict[str, str] | None = None,
        briefing: dict[str, str] | None = None,
        passages: list[Passage] | None = None,
        workflow: WorkflowDefinition,
        language: str = "en",
    ) -> AsyncIterator[str]:
        self._record(
            "stream_reply", transcript, open_slots, known_slots, language, clarifications,
            pending_confirmation, briefing, passages,
        )
        turn = self._turn_for("stream_reply", transcript, open_slots)
        if turn.reply_error is not None:
            raise turn.reply_error
        # Chunked, so streaming callers are exercised as streaming callers.
        for index, word in enumerate(turn.agent_message.split(" ")):
            yield word if index == 0 else f" {word}"

    async def extract_slots(
        self,
        *,
        transcript: list[Message],
        open_slots: list[SlotDefinition],
        known_slots: list[KnownSlot] | None = None,
        clarifications: dict[str, str] | None = None,
        pending_confirmation: dict[str, str] | None = None,
        briefing: dict[str, str] | None = None,
        candidate_slots: list[SlotDefinition] | None = None,
        workflow: WorkflowDefinition,
        language: str = "en",
    ) -> SlotExtractions:
        self._record(
            "extract_slots", transcript, open_slots, known_slots, language, clarifications,
            pending_confirmation, briefing, candidate_slots=candidate_slots,
        )
        turn = self._turn_for("extract_slots", transcript, open_slots)
        if turn.extraction_error is not None:
            raise turn.extraction_error
        return SlotExtractions(slot_extractions=list(turn.extractions), language=turn.language)

    async def generate_final_synthesis(
        self,
        *,
        transcript: list[Message],
        state,
        workflow: WorkflowDefinition,
    ) -> FinalSynthesis:
        # Same convention as the turn script: a scripted LLMFailure is raised,
        # not returned, so tests can exercise the final-call failure path.
        if isinstance(self._final_synthesis, LLMFailure):
            raise self._final_synthesis
        return self._final_synthesis

    def _record(
        self,
        method,
        transcript,
        open_slots,
        known_slots,
        language="en",
        clarifications=None,
        pending_confirmation=None,
        briefing=None,
        passages=None,
        candidate_slots=None,
    ) -> None:
        self.calls.append(
            {
                "method": method,
                "transcript": transcript,
                "open_slots": [s.name for s in open_slots],
                "known_slots": [s.name for s in known_slots or []],
                "language": language,
                # Recorded, not acted on. A scripted fake returns what it was
                # scripted with whatever it is asked, so the only way to assert
                # a rejection reason reached the model is to check what it was
                # handed — which is exactly the gap that let the original bug
                # sit behind green tests.
                "clarifications": dict(clarifications or {}),
                "pending_confirmation": dict(pending_confirmation or {}),
                "briefing": dict(briefing or {}),
                "passages": [p.source for p in passages or []],
                "candidate_slots": [s.name for s in candidate_slots or []],
            }
        )

    @property
    def extraction_calls(self) -> list[dict]:
        return [call for call in self.calls if call["method"] == "extract_slots"]
