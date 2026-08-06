from __future__ import annotations

from typing import AsyncIterator, Protocol

from engine.knowledge import Passage
from engine.schema import FinalSynthesis, KnownSlot, SlotExtractions
from engine.state import ConversationState, Message
from engine.workflow import DEFAULT_LANGUAGE, SlotDefinition, WorkflowDefinition


class LLMProvider(Protocol):
    """Conversation logic never depends on a specific vendor — only on this.
    Implementations must never let a vendor-specific exception escape;
    wrap failures as engine.exceptions.LLMFailure.

    Speaking and extracting are deliberately two calls, not one.

    A single call that returns both the prose and the structured extraction
    has to force a tool call, and forcing a tool call suppresses natural text
    — so nothing can be spoken until the entire JSON has been generated. On a
    live voice call that is dead air for the whole completion. Splitting them
    puts only `stream_reply` on the critical path: audio starts as soon as the
    first tokens land, while `extract_slots` runs against the same transcript
    to update slot state for the *next* turn.

    The split also happens to be more robust. Extraction stays a forced tool
    call, which matters on smaller/faster models — left optional, they skip it.

    Async, and streaming for the reply, because the caller that matters for
    latency is a media pipeline running inside an event loop."""

    def stream_reply(
        self,
        *,
        transcript: list[Message],
        open_slots: list[SlotDefinition],
        known_slots: list[KnownSlot],
        clarifications: dict[str, str] | None = None,
        pending_confirmation: dict[str, str] | None = None,
        briefing: dict[str, str] | None = None,
        passages: list[Passage] | None = None,
        workflow: WorkflowDefinition,
        language: str = DEFAULT_LANGUAGE,
    ) -> AsyncIterator[str]:
        """Yield the agent's next utterance as it is generated. Callers that
        don't stream (the text adapter) just join the chunks.

        `language` is the conversation's language, from `context`. It changes
        what the agent *speaks*, not what the engine stores — slot values are
        normalised the same way regardless.

        `clarifications` maps an open slot to why its last answer was rejected.
        It is what turns a re-ask into an explanation. `pending_confirmation`
        maps a `readback` slot to a value the agent has recorded but not yet
        confirmed out loud. `briefing` is what the organisation already knew
        before the conversation started (see `WorkflowDefinition.briefing`), so
        the agent can answer questions about it instead of denying it knows.

        `passages` are knowledge-base extracts relevant to what the user just
        asked (see KnowledgeBase). They reach only this call, never extraction:
        the record is built from what the *employee* said, and a policy
        document is not evidence about them."""
        ...

    async def extract_slots(
        self,
        *,
        transcript: list[Message],
        open_slots: list[SlotDefinition],
        known_slots: list[KnownSlot],
        clarifications: dict[str, str] | None = None,
        pending_confirmation: dict[str, str] | None = None,
        briefing: dict[str, str] | None = None,
        candidate_slots: list[SlotDefinition] | None = None,
        workflow: WorkflowDefinition,
        language: str = DEFAULT_LANGUAGE,
    ) -> SlotExtractions:
        """Structured extraction over the same transcript. Off the critical
        path — a caller may run this concurrently with, or after, the reply.

        Returns the whole container rather than just its list of slots: a turn
        can also report that the conversation's language changed, which is
        state about the conversation rather than about any one slot.

        `candidate_slots` are slots a branch currently rules out, offered here
        and nowhere else. They exist because one sentence often answers a yes/no
        question and the follow-up it unlocks at the same time, and without them
        the follow-up has no slot to go in at the moment it is said."""
        ...

    async def generate_final_synthesis(
        self,
        *,
        transcript: list[Message],
        state: ConversationState,
        workflow: WorkflowDefinition,
    ) -> FinalSynthesis: ...
