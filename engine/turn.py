from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable

from pydantic import BaseModel, ConfigDict, Field

from engine.events import ConversationEvent, EventType
from engine.knowledge import KnowledgeBase, NullKnowledgeBase, Passage
from engine.llm import LLMProvider
from engine.schema import KnownSlot, SlotExtraction, SlotExtractions
from engine.state import ConversationState, Message, SlotState, SlotStatus
from engine.workflow import DEFAULT_LANGUAGE, SlotDefinition, WorkflowDefinition

logger = logging.getLogger(__name__)


ReplyChunkHandler = Callable[[str], Awaitable[None]]
"""Called with each piece of the agent's reply as it is generated, so a
streaming transport can start speaking before the turn has finished."""

EXTRACTION_TRANSCRIPT_WINDOW = 6
"""How many trailing messages the extraction call sees (the reply call always
sees everything).

Extraction's job is to record what the *latest* message said; conversation
memory reaches it through the known-slots block, not the transcript. Handed
the full transcript, a model re-derives values from turns long past — "I'll be
a week late" from turn 2 gets re-applied to whatever date is now on file, and
a settled answer flaps between values on turns that never mentioned it. A
short window keeps enough context to resolve "yes, that would help" against
the question it answers, and makes deep re-derivation impossible."""


class TurnOutcome(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    new_state: ConversationState
    agent_message: str
    events: list[ConversationEvent] = Field(default_factory=list)
    is_complete: bool = False


class TurnPlan(BaseModel):
    """What the engine needs answered before it can advance a turn: which slots
    are still open, and what it already knows that the user might revise.

    Splits a turn into "decide what to ask about" and "apply what came back",
    which is what lets `handle_turn` run the reply and the extraction
    concurrently, and lets `complete`/`failed_turn` finish a turn without
    another LLM call."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    state: ConversationState
    open_slots: list[SlotDefinition] = Field(default_factory=list)
    known_slots: list[KnownSlot] = Field(default_factory=list)
    clarifications: dict[str, str] = Field(default_factory=dict)
    """Slot name -> why the last attempt at it was rejected.

    Only ever populated for slots that are also in `open_slots`; it is the
    difference between "ask this" and "ask this again, and say what was wrong".
    Carried on the plan rather than read off `state` inside the prompt builders
    so that prompts stay a pure function of their arguments."""

    candidate_slots: list[SlotDefinition] = Field(default_factory=list)
    """Slots a branch predicate currently rules out, shown to extraction only.

    A single sentence routinely answers a yes/no question and the follow-up that
    the yes unlocks: "I do need something, I can't lift anything heavy for a
    few weeks" is both `accommodation_needed` and `accommodation_details`. The
    second slot is NOT_APPLICABLE while its parent is unanswered, so it is not
    in `open_slots` and the model has nowhere to put the detail — which is how a
    perfectly clear answer ends up as a phrase stuffed into a boolean slot,
    rejected by the validator, taking the parent down with it.

    Offering them costs nothing in safety, because `apply_extractions` decides
    what actually lands: an extraction for a slot that is still NOT_APPLICABLE
    when the fixpoint loop finishes is dropped. Deliberately kept out of
    `open_slots` — the reply model must not start asking about branches that
    have not opened."""

    pending_confirmation: dict[str, str] = Field(default_factory=dict)
    """Slot name -> the recorded value the agent still has to read back.

    At most one entry. It keeps a turn alive that would otherwise have nothing
    open — see `ConversationState.awaiting_confirmation`."""

    events: list[ConversationEvent] = Field(default_factory=list)
    is_complete: bool = False
    """True when there was nothing left to ask — the caller must not call the
    LLM at all, and should finish via `TurnEngine.complete(plan)`."""


class TurnEngine:
    """Stateless: every call takes a ConversationState and returns a new one.
    No DB, no session, no in-memory conversation object survives across calls
    — that's what lets this be driven from independent HTTP requests (chat)
    and a long-lived voice pipeline process without them sharing memory, and
    what makes a dropped voice bot recoverable rather than a lost conversation."""

    def __init__(
        self,
        llm: LLMProvider,
        max_attempts_per_slot: int = 3,
        knowledge: KnowledgeBase | None = None,
        max_turns_open_per_slot: int | None = None,
        max_stalled_turns: int = 3,
    ) -> None:
        self._llm = llm
        self._max_attempts_per_slot = max_attempts_per_slot
        # None means "scale with the workflow" — see `_patience_for`. A fixed
        # number cannot be right for both a three-slot workflow and a ten-slot
        # one, and getting it too small is worse than too large: it throws away
        # an answer the user was about to give.
        self._max_turns_open_per_slot = max_turns_open_per_slot
        # Three turns of the employee saying things that record nothing. Two is
        # too eager — a policy question and a "sorry, say that again?" are both
        # normal and neither teaches the record anything. Past three, the agent
        # is asking something they are not going to answer.
        self._max_stalled_turns = max_stalled_turns
        # Defaults to a null implementation rather than None, so "no knowledge
        # base" needs no branch anywhere below.
        self._knowledge = knowledge or NullKnowledgeBase()

    def start(self, state: ConversationState, workflow: WorkflowDefinition) -> TurnOutcome:
        """Opening turn: no user message yet, just the greeting."""
        state = state.model_copy(deep=True)
        events = self._sync_relevance(state, workflow)
        opening = workflow.opening_message(state.context)
        return TurnOutcome(new_state=state, agent_message=opening, events=events)

    async def handle_turn(
        self,
        state: ConversationState,
        workflow: WorkflowDefinition,
        transcript: list[Message],
        on_reply_chunk: ReplyChunkHandler | None = None,
    ) -> TurnOutcome:
        """Run one complete turn.

        Reply and extraction are two separate LLM calls (see LLMProvider), and
        they are deliberately *concurrent*: extraction is dispatched first, then
        the reply is streamed while it is still in flight. Measured against a
        real model, the reply's first token lands around 1s while extraction
        takes about 4s — serialising them would put ~3s of dead air on every
        voice turn.

        Pass `on_reply_chunk` to receive the reply as it is generated (the voice
        pipeline pushes each chunk into TTS, so audio starts on the first
        token). Omit it and the turn simply resolves to the finished text.

        `transcript` must already include the user's latest message — the
        engine only reads it, it never appends to persisted history itself."""
        plan = self.plan_turn(state, workflow)
        if plan.is_complete:
            return self.complete(plan)

        # Dispatched before the reply stream is opened so the slower of the two
        # calls gets a head start.
        language = state.context.get("language", DEFAULT_LANGUAGE)
        briefing = workflow.briefing(state.context)

        # Before the reply, because the reply is what cites them. The knowledge
        # base decides whether this turn is worth a search at all, so an
        # ordinary answer costs nothing; a question costs one lookup. Failures
        # are the implementation's problem — search never raises.
        passages = await self._knowledge.search(_last_user_text(transcript))
        if passages:
            # Onto the plan's events, which every exit path from here folds
            # into its outcome — including `failed_turn`.
            plan.events.append(
                self._event(
                    plan.state,
                    EventType.KNOWLEDGE_RETRIEVED,
                    detail={
                        "sources": [p.source for p in passages],
                        "top_score": round(passages[0].score, 4),
                    },
                )
            )

        extraction = asyncio.create_task(
            self._llm.extract_slots(
                transcript=transcript[-EXTRACTION_TRANSCRIPT_WINDOW:],
                open_slots=plan.open_slots,
                known_slots=plan.known_slots,
                clarifications=plan.clarifications,
                pending_confirmation=plan.pending_confirmation,
                briefing=briefing,
                candidate_slots=plan.candidate_slots,
                workflow=workflow,
                language=language,
            )
        )

        chunks: list[str] = []
        try:
            async for chunk in self._llm.stream_reply(
                transcript=transcript,
                open_slots=plan.open_slots,
                known_slots=plan.known_slots,
                clarifications=plan.clarifications,
                pending_confirmation=plan.pending_confirmation,
                briefing=briefing,
                passages=passages,
                workflow=workflow,
                language=language,
            ):
                chunks.append(chunk)
                if on_reply_chunk is not None:
                    await on_reply_chunk(chunk)
        except Exception as exc:
            # Nothing to say: the turn is lost. Don't leave the extraction call
            # orphaned in the event loop.
            extraction.cancel()
            return self.failed_turn(plan, exc)

        reply = "".join(chunks).strip()

        try:
            extractions = await extraction
        except Exception as exc:
            # Survivable, unlike a failed reply: the user already heard an
            # answer, the slots just don't advance and get asked again.
            outcome = self.apply_extractions(
                plan, workflow, [], reply, extraction_failed=True
            )
            outcome.events.append(
                self._event(
                    plan.state,
                    EventType.LLM_ERROR,
                    detail={"error": str(exc), "phase": "extraction"},
                )
            )
            return outcome

        return self.apply_extractions(plan, workflow, extractions, reply)

    def plan_turn(self, state: ConversationState, workflow: WorkflowDefinition) -> TurnPlan:
        """Step 1 of a turn: recompute branch relevance and work out what is
        still open. Makes no LLM call, so a caller can act on the result (start
        streaming audio) before extraction has finished."""
        state = state.model_copy(deep=True)
        events = self._sync_relevance(state, workflow)

        # Ordered by workflow.slots (Python source, always stable) — never by
        # state.slots dict order, which is NOT guaranteed to survive a round
        # trip through a JSONB column (Postgres reorders object keys).
        open_slots = self._open_slots_in_declared_order(state, workflow)
        events.extend(
            self._give_up_on_unreached_slots(state, open_slots, self._patience_for(workflow))
        )
        open_slots = self._open_slots_in_declared_order(state, workflow)

        # Before the completeness check, not after. The user spent a turn to get
        # here, so this one is used up either way — and the giving-up sweep above
        # can finish a conversation on this very turn, which would otherwise
        # return a plan carrying the *stored* turn_index. `save_turn` rejects a
        # write that does not advance it, so the finished conversation would be
        # thrown away and the user would see their last answer do nothing.
        state.turn_index += 1

        pending = self._pending_confirmation(state, workflow)
        if not open_slots and not pending:
            return TurnPlan(state=state, events=events, is_complete=True)

        slot_map = workflow.slot_map()
        for name in pending:
            # Already FILLED, so it is not "open" in the usual sense — but the
            # prompt is built from open_slots, and a turn whose only business is
            # confirming a value needs that value in front of the model.
            if name in slot_map and slot_map[name] not in open_slots:
                open_slots = open_slots + [slot_map[name]]

        return TurnPlan(
            state=state,
            open_slots=open_slots,
            candidate_slots=[
                slot_def
                for slot_def in workflow.slots
                if state.slots[slot_def.name].status == SlotStatus.NOT_APPLICABLE
            ],
            known_slots=self._known_slots(state, workflow),
            clarifications={
                slot_def.name: state.slots[slot_def.name].last_error
                for slot_def in open_slots
                if state.slots[slot_def.name].last_error
            },
            pending_confirmation=pending,
            events=events,
        )

    def apply_extractions(
        self,
        plan: TurnPlan,
        workflow: WorkflowDefinition,
        extractions: SlotExtractions | list[SlotExtraction],
        agent_message: str,
        extraction_failed: bool = False,
    ) -> TurnOutcome:
        """Step 2 of a turn: fold what the model extracted back into state.

        Safe to call after the reply has already been spoken — the extraction
        only ever affects which slots are open *next* turn, never what was just
        said. That is what lets voice put this off the critical path.

        A bare list is still accepted so a caller that only cares about slots
        (and most tests) need not build a container."""
        if isinstance(extractions, SlotExtractions):
            reported_language = extractions.language
            extractions = extractions.slot_extractions
        else:
            reported_language = None

        state = plan.state
        slot_defs = workflow.slot_map()
        events = list(plan.events)

        # The user has now had a turn to respond to whatever was read back, so
        # any outstanding confirmation is discharged. `_apply_extraction` opens
        # a new one if this turn changed a readback slot's value — which is what
        # a correction looks like, and it deserves another readback.
        for slot_def in workflow.slots:
            if slot_def.readback:
                state.slots[slot_def.name].confirmed = True

        if reported_language:
            events.extend(self._apply_language(state, reported_language))

        # Slots stay revisable even once FILLED/DEFERRED — a user correcting an
        # earlier answer (e.g. a revised return date) or giving a late answer
        # after being deferred should update state, not be discarded. Only
        # NOT_APPLICABLE and REFUSED are truly closed to further extraction.
        revisable = {
            SlotStatus.OPEN,
            SlotStatus.NEEDS_CLARIFICATION,
            SlotStatus.FILLED,
            SlotStatus.DEFERRED,
        }

        # Applied to a fixpoint rather than in one pass, because an extraction
        # can *open* the slot another extraction in the same batch belongs to:
        # "No, and I'd rather not say why" answers `open_to_transfer` and
        # refuses `decline_reason`, but `decline_reason` is NOT_APPLICABLE
        # until the first one lands — a single pass silently discards the
        # second half of what the user said. Each round applies whatever is
        # currently applicable, then re-runs the branch predicates so the next
        # round sees the slots that just opened. Terminates because a round
        # that applies nothing new stops the loop.
        pending = list(extractions)
        while pending:
            deferred_to_next_round: list[SlotExtraction] = []
            applied_any = False
            for extraction in pending:
                slot_def = slot_defs.get(extraction.slot_name)
                if slot_def is None:
                    continue
                if state.slots[slot_def.name].status in revisable:
                    event = self._apply_extraction(state, slot_def, extraction)
                    if event is not None:
                        events.append(event)
                    applied_any = True
                else:
                    deferred_to_next_round.append(extraction)
            pending = deferred_to_next_round
            events.extend(self._sync_relevance(state, workflow))
            if not applied_any:
                # Nothing moved, so nothing will: the remaining extractions are
                # for slots that are genuinely closed (NOT_APPLICABLE for this
                # conversation, or REFUSED) and are correctly dropped.
                break

        # Progress is anything the record did not already know. A turn that
        # only produced a rejection or a clarification counts as no progress:
        # the employee said something, but nothing was learned from it.
        #
        # A turn whose extraction call never completed is not counted at all.
        # The stall counter exists to detect an employee who is not going to
        # answer, and an outage on our side is not evidence about them — a
        # rate limit, an expired key or an exhausted account would otherwise
        # look exactly like a stalled conversation and defer every slot at
        # once, turning a temporary failure into a permanently thin record.
        if not extraction_failed:
            progressed = any(
                event.event_type in (EventType.SLOT_FILLED, EventType.SLOT_REFUSED)
                for event in events
            )
            state.turns_without_progress = (
                0 if progressed else state.turns_without_progress + 1
            )
        else:
            # Same reasoning for the per-slot ceiling, which `plan_turn` already
            # ticked before anyone could know the call would fail. Give the turn
            # back, so an outage cannot spend a slot's patience on our behalf.
            for name in state.open_slot_names():
                state.slots[name].turns_open = max(0, state.slots[name].turns_open - 1)

        if not state.open_slot_names() and not self._pending_confirmation(state, workflow):
            return self._complete(state, events, agent_message=agent_message)

        return TurnOutcome(new_state=state, agent_message=agent_message, events=events)

    def complete(self, plan: TurnPlan) -> TurnOutcome:
        """Finish a turn that had nothing left to ask (`plan.is_complete`)."""
        return self._complete(plan.state, list(plan.events))

    def failed_turn(self, plan: TurnPlan, error: Exception) -> TurnOutcome:
        """The LLM could not be reached or produced nothing usable. State is
        left untouched apart from the turn counter, so the user can simply try
        again — an LLMFailure must never surface as an exception to a caller."""
        events = list(plan.events)
        events.append(self._event(plan.state, EventType.LLM_ERROR, detail={"error": str(error)}))
        events.append(self._event(plan.state, EventType.LLM_RETRY))
        return TurnOutcome(
            new_state=plan.state,
            agent_message="Sorry, I had trouble with that — could you say that again?",
            events=events,
        )

    def _apply_extraction(
        self, state: ConversationState, slot_def: SlotDefinition, extraction: SlotExtraction
    ) -> ConversationEvent | None:
        slot_state = state.slots[slot_def.name]

        if extraction.resolution == "refused":
            slot_state.status = SlotStatus.REFUSED
            return self._event(state, EventType.SLOT_REFUSED, slot_def.name)

        if extraction.resolution == "unresolved":
            return self._mark_unresolved(
                state,
                slot_state,
                detail={"reason": "llm_marked_unresolved"},
                explanation="their last answer was not clear enough to record",
            )

        # 'answered' with no value: the model believes it got an answer but sent
        # nothing usable. Logged distinctly from a genuine 'unresolved' because
        # the two need opposite fixes — this one is a schema/prompt problem on
        # our side, not an ambiguous user.
        if extraction.value is None:
            return self._mark_unresolved(
                state,
                slot_state,
                detail={"reason": "answered_without_value"},
                explanation="their last answer did not come through with a usable value",
            )

        try:
            cleaned = slot_def.validate_value(extraction.value)
        except Exception as exc:
            return self._mark_unresolved(
                state,
                slot_state,
                detail={"reason": "validation_failed", "rejected_value": _jsonable(extraction.value), "error": str(exc)},
                explanation=str(exc),
            )

        # The model re-reporting a value that is already on file is not a
        # revision — nothing changes, so no event. Without this, every
        # re-report lands in the event log as another SLOT_FILLED. Compared in
        # JSON form because the stored value has been through the JSONB column
        # (a date comes back as its ISO string) while `cleaned` has not.
        if slot_state.status == SlotStatus.FILLED and _jsonable(slot_state.value) == _jsonable(cleaned):
            return None

        # Only when it *changed*: a model that re-reports the same value every
        # turn would otherwise keep the conversation alive indefinitely.
        if slot_def.readback and slot_state.value != cleaned:
            slot_state.confirmed = False

        slot_state.value = cleaned
        slot_state.status = SlotStatus.FILLED
        slot_state.attempts = 0
        # A slot that lands has not been "waiting" for anything. If a later
        # correction reopens it, it gets the full patience again rather than
        # inheriting a count from before it was ever answered.
        slot_state.turns_open = 0
        # A slot that eventually landed must not keep complaining about how it
        # got there — the next prompt would ask the model to explain a problem
        # that is already resolved.
        slot_state.last_error = None
        detail = {"value": _jsonable(cleaned)}
        # The raw value too, when normalising changed it. "mornings" becomes
        # `morning`, a spoken number becomes `+34...`, and this event log is the
        # only place the record and the transcript can be compared.
        raw = _jsonable(extraction.value)
        if raw != detail["value"]:
            detail["raw"] = raw
        return self._event(state, EventType.SLOT_FILLED, slot_def.name, detail=detail)

    def _patience_for(self, workflow: WorkflowDefinition) -> int:
        """How many turns a slot may sit unanswered before the engine drops it.

        One turn per slot in the workflow, plus two. The worst legitimate case
        is a conversation that resolves exactly one slot per turn, which is what
        happens when an employee answers narrowly; the last slot in declaration
        order then waits for every other one before its turn comes. Anything
        less than that deferred a question the user was about to answer — the
        cost of being too patient is a slightly longer conversation, and the
        cost of being too impatient is a discarded answer."""
        if self._max_turns_open_per_slot is not None:
            return self._max_turns_open_per_slot
        return len(workflow.slots) + 2

    def _give_up_on_unreached_slots(
        self, state: ConversationState, open_slots: list[SlotDefinition], limit: int
    ) -> list[ConversationEvent]:
        """Defer a slot that has been offered to the model repeatedly and never
        asked about.

        `attempts` only moves when an answer was tried and rejected, so it
        cannot see this case: nobody ever asked, so nothing was ever tried. The
        slot stays OPEN at zero attempts forever, the conversation can never
        complete, and finalization never runs — a record with a summary and a
        structured output is replaced by no record at all, which is worse than
        the one missing field.

        Giving up is the right call rather than pressing harder. A human
        interviewer also finishes with something unasked, and DEFERRED already
        means exactly that: not answered, not assumed, visible to whoever reads
        the output. It is also not final — DEFERRED slots stay revisable, so a
        late answer still lands."""
        stalled = state.turns_without_progress >= self._max_stalled_turns
        events: list[ConversationEvent] = []
        for slot_def in open_slots:
            slot_state = state.slots[slot_def.name]
            slot_state.turns_open += 1
            if not stalled and slot_state.turns_open < limit:
                continue
            slot_state.status = SlotStatus.DEFERRED
            events.append(
                self._event(
                    state,
                    EventType.SLOT_DEFERRED,
                    slot_def.name,
                    detail={
                        "reason": "conversation_stalled" if stalled else "never_reached",
                        "turns_open": slot_state.turns_open,
                        "turns_without_progress": state.turns_without_progress,
                    },
                )
            )
        return events

    def _mark_unresolved(
        self,
        state: ConversationState,
        slot_state: SlotState,
        detail: dict | None = None,
        explanation: str | None = None,
    ) -> ConversationEvent:
        """`explanation` is the half of this the *user* eventually hears.

        `detail` goes to the event log for whoever is debugging; `explanation`
        goes onto the slot and from there into the next turn's prompt, so the
        agent asks again knowing what was wrong with the last answer."""
        slot_state.attempts += 1
        slot_state.last_error = explanation
        if slot_state.attempts >= self._max_attempts_per_slot:
            slot_state.status = SlotStatus.DEFERRED
            return self._event(state, EventType.SLOT_DEFERRED, slot_state.name, detail=detail)
        slot_state.status = SlotStatus.NEEDS_CLARIFICATION
        return self._event(state, EventType.SLOT_NEEDS_CLARIFICATION, slot_state.name, detail=detail)

    def _known_slots(
        self, state: ConversationState, workflow: WorkflowDefinition
    ) -> list[KnownSlot]:
        """Slots that are revisable but not currently being asked about. The
        model has to be told these exist, or it can never report the revision
        that `_apply_extraction` is willing to accept — see KnownSlot."""
        known: list[KnownSlot] = []
        for slot_def in workflow.slots:
            status = state.slots[slot_def.name].status
            if status not in (SlotStatus.FILLED, SlotStatus.DEFERRED):
                continue
            known.append(
                KnownSlot(
                    name=slot_def.name,
                    description=slot_def.description,
                    value=_jsonable(state.slots[slot_def.name].value),
                    already_answered=status == SlotStatus.FILLED,
                )
            )
        return known

    def _pending_confirmation(
        self, state: ConversationState, workflow: WorkflowDefinition
    ) -> dict[str, str]:
        """The readback slot still awaiting a yes, if there is one.

        Only ever a FILLED slot — a value that was rejected, refused or branched
        away since being recorded has nothing left to confirm."""
        for slot_def in workflow.slots:
            if not slot_def.readback:
                continue
            slot_state = state.slots.get(slot_def.name)
            if slot_state is None or slot_state.confirmed:
                continue
            if slot_state.status == SlotStatus.FILLED:
                return {slot_def.name: str(slot_state.value)}
        return {}

    def _open_slots_in_declared_order(
        self, state: ConversationState, workflow: WorkflowDefinition
    ) -> list[SlotDefinition]:
        open_statuses = (SlotStatus.OPEN, SlotStatus.NEEDS_CLARIFICATION)
        return [slot_def for slot_def in workflow.slots if state.slots[slot_def.name].status in open_statuses]

    def _apply_language(
        self, state: ConversationState, language: str
    ) -> list[ConversationEvent]:
        """Persist a language the user switched to mid-conversation.

        The reply for *this* turn is already in the new language without any of
        this — the reply prompt tells the model to follow whoever it is talking
        to, and it does. What this adds is memory. Extraction runs concurrently
        with the reply, so by the time we get here the sentence has been said;
        recording it is what stops the *next* turn reverting, and chat has no
        other memory between requests, so without it a switch survives exactly
        one turn and then evaporates on reload.

        Written to `context` rather than to a slot: it is a property of the
        conversation, not an answer the workflow asked for."""
        previous = state.context.get("language", DEFAULT_LANGUAGE)
        if language == previous:
            return []
        state.context["language"] = language
        logger.info("conversation language changed %r -> %r", previous, language)
        return [
            self._event(
                state,
                EventType.LANGUAGE_CHANGED,
                detail={"from": previous, "to": language},
            )
        ]

    def _sync_relevance(
        self, state: ConversationState, workflow: WorkflowDefinition
    ) -> list[ConversationEvent]:
        """Recompute branch predicates every turn — a slot can flip relevance
        in either direction as other slots get filled (e.g. accommodation
        details becomes relevant only once accommodation_needed is True)."""
        events: list[ConversationEvent] = []
        terminal = (SlotStatus.FILLED, SlotStatus.REFUSED, SlotStatus.DEFERRED)
        for slot_def in workflow.slots:
            slot_state = state.slots.setdefault(slot_def.name, SlotState(name=slot_def.name))
            relevant = slot_def.is_relevant(state)
            if not relevant and slot_state.status not in (*terminal, SlotStatus.NOT_APPLICABLE):
                slot_state.status = SlotStatus.NOT_APPLICABLE
                events.append(self._event(state, EventType.SLOT_NOT_APPLICABLE, slot_def.name))
            elif relevant and slot_state.status == SlotStatus.NOT_APPLICABLE:
                slot_state.status = SlotStatus.OPEN
                # A slot can be rejected, closed by a branch, and reopened when
                # the user changes their mind again — at which point a retained
                # complaint is about a value they never re-said, and the agent
                # would apologise for it.
                slot_state.last_error = None
                # Same reasoning for the patience counter: a branch that opens
                # late is a question being asked for the first time, however
                # long the conversation has been running.
                slot_state.turns_open = 0
        return events

    def _complete(
        self, state: ConversationState, events: list[ConversationEvent], agent_message: str | None = None
    ) -> TurnOutcome:
        state.is_complete = True
        events.append(self._event(state, EventType.CONVERSATION_COMPLETED))
        message = agent_message or "Thanks — that's everything I needed. Take care, and welcome back!"
        return TurnOutcome(new_state=state, agent_message=message, events=events, is_complete=True)

    def _event(
        self,
        state: ConversationState,
        event_type: EventType,
        slot_name: str | None = None,
        detail: dict | None = None,
    ) -> ConversationEvent:
        return ConversationEvent(
            conversation_id=state.conversation_id,
            turn_index=state.turn_index,
            event_type=event_type,
            slot_name=slot_name,
            detail=detail or {},
        )


def _jsonable(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _last_user_text(transcript: list[Message]) -> str:
    for message in reversed(transcript):
        if message.role == "user":
            return message.content
    return ""
