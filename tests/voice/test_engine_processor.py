from __future__ import annotations

import asyncio
from datetime import date, timedelta

import pytest
from pipecat.frames.frames import (
    EndWorkerFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TextFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from engine.conversation import ConversationRunner
from engine.persistence import ConcurrentModificationError, InMemoryPersistenceStore
from engine.registry import WorkflowRegistry
from engine.state import ConversationState, Message
from voice.engine_processor import ConversationEngineProcessor
from workflows.employee_return.definition import EMPLOYEE_RETURN_WORKFLOW


@pytest.fixture
def workflows() -> WorkflowRegistry:
    registry = WorkflowRegistry()
    registry.register(EMPLOYEE_RETURN_WORKFLOW)
    return registry


@pytest.fixture
def store() -> InMemoryPersistenceStore:
    """No Django, no Postgres, no audio devices — the processor is exercised
    against the same in-memory store the engine tests use."""
    store = InMemoryPersistenceStore()
    state = ConversationState(
        workflow_name=EMPLOYEE_RETURN_WORKFLOW.name, context={"employee_name": "David"}
    )
    store.seed(state, transcript=[Message(role="agent", content="Hi David, got a few minutes?")])
    return store


@pytest.fixture
def processor(store, workflows, fake_llm) -> ConversationEngineProcessor:
    conversation_id = next(iter(store._states))
    proc = ConversationEngineProcessor(
        runner=ConversationRunner(store=store, llm=fake_llm, workflows=workflows),
        conversation_id=conversation_id,
    )
    return proc


@pytest.fixture
def pushed(processor, monkeypatch) -> list:
    frames = []

    async def _push(frame, direction=FrameDirection.DOWNSTREAM):
        frames.append((frame, direction))

    monkeypatch.setattr(processor, "push_frame", _push)
    # FrameProcessor.process_frame does setup work we don't need here; the unit
    # under test is everything after it.
    monkeypatch.setattr(
        "pipecat.processors.frame_processor.FrameProcessor.process_frame",
        _noop_process_frame,
    )
    return frames


async def _noop_process_frame(self, frame, direction):
    return None


def _transcription(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="user", timestamp="2026-08-05T00:00:00Z")


async def _say(processor, *fragments: str) -> None:
    """One complete utterance: transcript fragments, then VAD end-of-speech."""
    for fragment in fragments:
        await processor.process_frame(_transcription(fragment), FrameDirection.DOWNSTREAM)
    await processor.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    if processor._turn is not None:
        await asyncio.gather(processor._turn, return_exceptions=True)


async def test_utterance_drives_a_turn_and_streams_text(processor, pushed, store):
    await _say(processor, "yes")

    # UserStoppedSpeakingFrame is forwarded downstream too, so filter rather
    # than index.
    kinds = [
        type(f)
        for f, _ in pushed
        if isinstance(f, (LLMFullResponseStartFrame, LLMFullResponseEndFrame, TextFrame))
    ]
    assert kinds[0] is LLMFullResponseStartFrame
    assert kinds[-1] is LLMFullResponseEndFrame
    # The reply arrives as several TextFrames rather than one, which is what
    # lets the TTS service start speaking on the first sentence.
    assert sum(1 for k in kinds if k is TextFrame) > 1

    spoken = "".join(f.text for f, _ in pushed if isinstance(f, TextFrame))
    assert spoken.strip() != ""


async def test_the_turn_is_persisted_through_the_same_runner(processor, pushed, store):
    conversation_id = processor._conversation_id
    await _say(processor, "yes")

    transcript = await store.load_transcript(conversation_id)
    assert transcript[-2].role == "user"
    assert transcript[-2].content == "yes"
    assert transcript[-1].role == "agent"

    state = await store.load_state(conversation_id)
    assert state.slots["availability_confirmed"].value is True


async def test_empty_transcription_is_ignored(processor, pushed):
    await _say(processor, "   ")
    assert not any(isinstance(f, LLMFullResponseStartFrame) for f, _ in pushed)


async def test_non_transcription_frames_are_forwarded(processor, pushed):
    frame = TTSSpeakFrame("hello")
    await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
    assert [f for f, _ in pushed] == [frame]


async def test_concurrency_loss_re_prompts_instead_of_killing_the_call(
    processor, pushed, monkeypatch
):
    """A crashed processor takes the whole media session down with it. Losing a
    write race must degrade to 'say that again', not drop the call."""

    async def _raise(*args, **kwargs):
        raise ConcurrentModificationError("simulated race")

    monkeypatch.setattr(processor._runner, "advance", _raise)
    await _say(processor, "yes")

    spoken = [f for f, _ in pushed if isinstance(f, TTSSpeakFrame)]
    assert len(spoken) == 1
    assert "say that again" in spoken[0].text.lower()


async def test_unexpected_errors_do_not_escape(processor, pushed, monkeypatch):
    async def _raise(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(processor._runner, "advance", _raise)
    await _say(processor, "yes")

    assert any(isinstance(f, TTSSpeakFrame) for f, _ in pushed)


async def test_completed_conversation_ends_the_call(processor, pushed, store, workflows):
    conversation_id = processor._conversation_id
    # One answer per open slot, in declaration order, skipping the ones that
    # never open. The date is relative because `return_date` is validated
    # against a window around today.
    return_date = (date.today() + timedelta(days=15)).isoformat()
    for answer in ["yes", return_date, "yes", "no", "40", "morning", "no"]:
        state = await store.load_state(conversation_id)
        if state.is_complete:
            break
        await _say(processor, answer)

    state = await store.load_state(conversation_id)
    assert state.is_complete is True
    assert any(isinstance(f, EndWorkerFrame) for f, _ in pushed)
    assert store.final_output_for(conversation_id) is not None


async def test_fragmented_transcripts_become_one_turn(processor, pushed, store):
    """Regression, from a real call: Deepgram finalises whenever its endpointing
    threshold is met, so one sentence with a natural pause arrives as several
    TranscriptionFrames. Running a turn per frame queued up several turns for
    one utterance, and stale answers surfaced seconds later while the user was
    already saying something else."""
    conversation_id = processor._conversation_id

    await _say(processor, "yes I'm all set,", "coming back", "on 2026-08-21")

    starts = [f for f, _ in pushed if isinstance(f, LLMFullResponseStartFrame)]
    assert len(starts) == 1, "one utterance must produce exactly one turn"

    transcript = await store.load_transcript(conversation_id)
    assert transcript[-2].content == "yes I'm all set, coming back on 2026-08-21"


async def test_user_stopped_before_transcript_still_runs_the_turn(processor, pushed, store):
    """VAD reacts to silence while STT still has audio in flight, so
    UserStoppedSpeakingFrame can land before the final transcript. The turn has
    to fire on whichever arrives second, or the agent goes mute."""
    await processor.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert not any(isinstance(f, LLMFullResponseStartFrame) for f, _ in pushed)

    await processor.process_frame(_transcription("yes"), FrameDirection.DOWNSTREAM)
    assert processor._turn is not None
    await asyncio.gather(processor._turn, return_exceptions=True)

    assert any(isinstance(f, LLMFullResponseStartFrame) for f, _ in pushed)
    state = await store.load_state(processor._conversation_id)
    assert state.slots["availability_confirmed"].value is True


async def test_barge_in_cancels_the_in_flight_turn(processor, pushed, store, monkeypatch):
    """Regression, from a real call: the agent talked over itself. Nothing
    cancelled an in-flight turn when the user started speaking again, so its
    reply kept streaming into TTS underneath the new utterance."""
    released = asyncio.Event()

    async def _slow_advance(conversation_id, user_text, on_reply_chunk=None):
        await on_reply_chunk("I was ")
        await released.wait()  # never released — stands in for a slow LLM
        await on_reply_chunk("still talking")

    monkeypatch.setattr(processor._runner, "advance", _slow_advance)

    await processor.process_frame(_transcription("yes"), FrameDirection.DOWNSTREAM)
    await processor.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0)  # let the turn start and emit its first chunk

    await processor.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    assert processor._turn.cancelled() or processor._turn.done()
    spoken = "".join(f.text for f, _ in pushed if isinstance(f, TextFrame))
    assert "still talking" not in spoken


async def test_barge_in_clears_pending_transcript(processor, pushed):
    """A half-spoken utterance abandoned mid-sentence must not be prepended to
    whatever the user says next."""
    await processor.process_frame(_transcription("actually wait"), FrameDirection.DOWNSTREAM)
    await processor.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    assert processor._awaiting_transcript is False


async def test_missing_end_of_turn_signal_still_runs_the_turn(store, workflows, fake_llm):
    """Safety net for the bug above: if the pipeline never delivers an
    end-of-turn signal, a buffered transcript must not sit there forever with
    the bot silent. Late is recoverable; mute is not."""
    conversation_id = next(iter(store._states))
    processor = ConversationEngineProcessor(
        runner=ConversationRunner(store=store, llm=fake_llm, workflows=workflows),
        conversation_id=conversation_id,
        fallback_seconds=0.05,
    )
    frames = []

    async def _push(frame, direction=FrameDirection.DOWNSTREAM):
        frames.append(frame)

    processor.push_frame = _push

    # Transcript arrives; no UserStoppedSpeakingFrame ever follows.
    await processor.process_frame(_transcription("yes"), FrameDirection.DOWNSTREAM)
    assert not any(isinstance(f, LLMFullResponseStartFrame) for f in frames)

    await asyncio.sleep(0.15)
    if processor._turn is not None:
        await asyncio.gather(processor._turn, return_exceptions=True)

    assert any(isinstance(f, LLMFullResponseStartFrame) for f in frames)
    state = await store.load_state(conversation_id)
    assert state.slots["availability_confirmed"].value is True


async def test_fallback_does_not_fire_when_the_turn_ends_normally(processor, pushed, store):
    """The safety net must not double-run a turn that already completed."""
    processor._fallback_seconds = 0.05
    await _say(processor, "yes")
    starts_before = len([f for f, _ in pushed if isinstance(f, LLMFullResponseStartFrame)])

    await asyncio.sleep(0.15)
    starts_after = len([f for f, _ in pushed if isinstance(f, LLMFullResponseStartFrame)])
    assert starts_after == starts_before == 1


def _interim(text: str) -> InterimTranscriptionFrame:
    return InterimTranscriptionFrame(text=text, user_id="user", timestamp="2026-08-05T00:00:00Z")


async def test_interim_transcripts_are_consumed_not_forwarded(processor, pushed):
    """`interim_results=True` means Deepgram emits a partial every few hundred
    milliseconds. `InterimTranscriptionFrame` subclasses `TextFrame` but *not*
    `TranscriptionFrame`, so an isinstance check written against the latter
    misses it entirely and every partial gets pushed downstream — where it
    shows up in the transport's event stream as text the bot produced.

    This processor doesn't use interims: turn boundaries come from VAD and the
    buffer only wants finals. So they stop here."""
    await processor.process_frame(_interim("yes I thi"), FrameDirection.DOWNSTREAM)
    await processor.process_frame(_interim("yes I think so"), FrameDirection.DOWNSTREAM)

    assert [f for f, _ in pushed] == []
    assert processor._buffer == []


async def test_a_late_final_transcript_does_not_run_a_second_turn(processor, pushed, store):
    """Deepgram can emit a final *after* VAD has already called end-of-speech —
    `utterance_end_ms` is 1200ms and the VAD stop threshold is shorter.

    That trailing final lands with the turn already run and the buffer cleared,
    so it re-arms the fallback and, seconds later, the bot answers a fragment
    of an utterance it already replied to. On a live call that reads as the bot
    talking to itself."""
    processor._fallback_seconds = 0.05
    await _say(processor, "yes")
    assert len([f for f, _ in pushed if isinstance(f, LLMFullResponseStartFrame)]) == 1

    await processor.process_frame(_transcription("that's right"), FrameDirection.DOWNSTREAM)
    await asyncio.sleep(0.2)
    if processor._turn is not None:
        await asyncio.gather(processor._turn, return_exceptions=True)

    starts = len([f for f, _ in pushed if isinstance(f, LLMFullResponseStartFrame)])
    assert starts == 1, f"the trailing final ran a second turn ({starts} turns for one utterance)"


async def test_a_pause_mid_sentence_does_not_lose_the_first_half(processor, pushed, store):
    """VAD decides a turn ended after 0.8s of silence, but people pause for
    longer than that inside a sentence — especially on an open question like
    "what accommodations would help?".

    When that happens the turn starts on a partial utterance, the user carries
    on, and `UserStartedSpeakingFrame` cancels the in-flight turn. The words it
    was carrying must come back: the user was still talking, not correcting
    themselves, and dropping them means the agent answers the tail of a
    sentence it never heard the start of."""
    await processor.process_frame(_transcription("It would"), FrameDirection.DOWNSTREAM)
    await processor.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    # They carry on before the agent has said anything.
    await processor.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await processor.process_frame(
        _transcription("be really helpful to have a chair"), FrameDirection.DOWNSTREAM
    )
    await processor.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    if processor._turn is not None:
        await asyncio.gather(processor._turn, return_exceptions=True)

    transcript = await store.load_transcript(processor._conversation_id)
    said = [m.content for m in transcript if m.role == "user"]
    assert said == ["It would be really helpful to have a chair"], said


async def test_talking_over_the_agent_still_discards_the_old_utterance(processor, pushed, store):
    """The other half of the rule. Once the agent has started answering, the
    user talking is a real interruption — they have heard the start of the
    reply and are redirecting — so the utterance being answered is stale and
    must not be glued onto the front of the new one."""
    await _say(processor, "yes")  # runs to completion; the agent replies
    assert any(isinstance(f, TextFrame) for f, _ in pushed)

    await processor.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await processor.process_frame(_transcription("actually, no"), FrameDirection.DOWNSTREAM)
    await processor.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    if processor._turn is not None:
        await asyncio.gather(processor._turn, return_exceptions=True)

    said = [m.content for m in await store.load_transcript(processor._conversation_id)
            if m.role == "user"]
    assert said == ["yes", "actually, no"], said


async def test_an_interrupted_reply_does_not_replay_its_question(processor, pushed, store):
    """A turn cancelled *while speaking* is dropped whole — the user's words
    included. Restoring them there would make the agent answer a question it
    was already halfway through answering when it got cut off."""
    await processor.process_frame(_transcription("I think so"), FrameDirection.DOWNSTREAM)
    await processor.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    if processor._turn is not None:
        await asyncio.gather(processor._turn, return_exceptions=True)

    # Reply delivered, so this is an interruption rather than a pause.
    await processor.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    assert processor._buffer == []
