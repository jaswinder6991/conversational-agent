from __future__ import annotations

from uuid import UUID

from engine.finalize import FinalizationEngine
from engine.knowledge import KnowledgeBase
from engine.llm import LLMProvider
from engine.persistence import PersistenceStore
from engine.registry import WorkflowRegistry
from engine.registry import registry as default_registry
from engine.state import Message
from engine.turn import ReplyChunkHandler, TurnEngine, TurnOutcome


class ConversationRunner:
    """Binds the stateless TurnEngine to a PersistenceStore: load → turn →
    finalize → save.

    Both UI adapters (text chat, voice) drive conversations through this, so
    the ordering below exists exactly once rather than once per transport —
    which is what actually makes "two adapters, one engine" true.

    Ordering matters and is deliberate:
      * finalization runs *before* save_turn, so its events land in the same
        write as the turn that triggered it rather than being dropped
        (append_final_synthesis takes no events);
      * append_final_synthesis runs *after* save_turn, so a caller that loses
        the concurrency race writes no output at all rather than half of it.
    """

    def __init__(
        self,
        store: PersistenceStore,
        llm: LLMProvider,
        workflows: WorkflowRegistry | None = None,
        max_attempts_per_slot: int = 3,
        knowledge: KnowledgeBase | None = None,
    ) -> None:
        self._store = store
        self._llm = llm
        self._workflows = workflows or default_registry
        self._engine = TurnEngine(
            llm=llm, max_attempts_per_slot=max_attempts_per_slot, knowledge=knowledge
        )
        self._finalizer = FinalizationEngine(llm=llm)

    async def advance(
        self,
        conversation_id: UUID,
        user_text: str,
        on_reply_chunk: ReplyChunkHandler | None = None,
    ) -> TurnOutcome:
        """Advance one turn. Raises ConcurrentModificationError if another
        caller already advanced past this turn — callers should treat that as
        "someone else won, re-render current state", not as a failure.

        `on_reply_chunk` streams the reply out as it is generated. The voice
        pipeline uses it to push text into TTS immediately; the text adapter
        omits it. Everything after that point — finalization, ordering,
        persistence — is identical for both, which is the whole reason this
        class exists."""
        state = await self._store.load_state(conversation_id)
        workflow = self._workflows.get(state.workflow_name)
        transcript = await self._store.load_transcript(conversation_id)

        user_message = Message(role="user", content=user_text)
        outcome = await self._engine.handle_turn(
            state, workflow, transcript + [user_message], on_reply_chunk
        )
        agent_message = Message(role="agent", content=outcome.agent_message)

        events = list(outcome.events)
        finalization = None
        if outcome.is_complete:
            finalization = await self._finalizer.finalize(
                outcome.new_state, workflow, transcript + [user_message, agent_message]
            )
            events.extend(finalization.events)

        await self._store.save_turn(outcome.new_state, [user_message, agent_message], events)

        if finalization is not None:
            await self._store.append_final_synthesis(
                conversation_id, finalization.output, finalization.synthesis
            )

        return outcome
