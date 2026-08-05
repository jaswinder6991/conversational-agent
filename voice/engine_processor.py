from __future__ import annotations

import asyncio
import logging
from uuid import UUID

from pipecat.frames.frames import (
    EndWorkerFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from engine.conversation import ConversationRunner
from engine.persistence import ConcurrentModificationError

logger = logging.getLogger(__name__)


class ConversationEngineProcessor(FrameProcessor):
    """Sits where a pipecat LLM service normally sits, and hands control to
    `ConversationRunner` instead.

    This is the whole point of the voice integration: pipecat owns the media
    (transport, VAD, turn detection, STT, TTS, interruptions) and owns *none*
    of the conversation. Which slot is still open, what counts as an answer,
    when the conversation is finished and what the structured output looks like
    are all decided by the same engine the text adapter drives, against the
    same Postgres-backed state. Nothing about the workflow is duplicated here.

    Downstream this emits the frames a pipecat LLM service would emit —
    `LLMFullResponseStartFrame`, a stream of `TextFrame`, then
    `LLMFullResponseEndFrame` — so the TTS service performs its normal
    sentence-boundary aggregation and starts speaking on the first sentence
    rather than waiting for the whole reply.

    **Turn boundaries are VAD-driven, not transcription-driven.** Deepgram
    finalises a transcript every time its endpointing threshold is met, so one
    spoken sentence containing a natural pause ("I'll be back on… the 15th")
    arrives as two or three `TranscriptionFrame`s. Treating each as a turn
    produced several queued turns for one utterance, and the agent would answer
    a stale fragment seconds later, on top of whatever the user was saying by
    then. Instead transcripts accumulate and a turn runs when VAD says the user
    actually stopped."""

    def __init__(
        self,
        runner: ConversationRunner,
        conversation_id: UUID,
        fallback_seconds: float = 4.0,
    ) -> None:
        super().__init__()
        self._runner = runner
        self._conversation_id = conversation_id
        self._turn: asyncio.Task | None = None
        self._buffer: list[str] = []
        # `UserStoppedSpeakingFrame` can arrive before the final transcript
        # (VAD reacts to silence, STT still has audio in flight) or after it.
        # This flag makes the turn fire on whichever lands second.
        self._awaiting_transcript = False
        # Safety net. This processor waits for an end-of-turn signal it does not
        # generate itself, so a pipeline missing the stage that produces one
        # leaves it waiting forever — the bot transcribes and never replies,
        # silently. That happened. Rather than trusting the pipeline to be
        # assembled correctly, a buffered transcript that goes this long with no
        # end-of-turn signal is treated as the end of the turn.
        self._fallback_seconds = fallback_seconds
        self._fallback: asyncio.Task | None = None
        # What the in-flight turn is carrying, and whether the agent has
        # actually started answering it. Together they decide whether cancelling
        # that turn should throw the user's words away — see
        # `_cancel_in_flight_turn`.
        self._in_flight_text = ""
        self._reply_started = False
        # ...and it is a *startup* net, not a per-turn one. Once a single
        # UserStoppedSpeakingFrame has arrived, the pipeline is proven to
        # produce end-of-turn signals and the timer is never armed again. See
        # `_arm_fallback` for what goes wrong otherwise.
        self._end_of_turn_signal_seen = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, (UserStartedSpeakingFrame, InterruptionFrame)):
            await self._cancel_in_flight_turn()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterimTranscriptionFrame):
            # Consumed, not forwarded. `interim_results=True` makes Deepgram
            # emit a partial every few hundred milliseconds, and
            # InterimTranscriptionFrame subclasses TextFrame *without*
            # subclassing TranscriptionFrame — so it slips past the check
            # below and lands downstream, where the transport reports it as
            # bot output. Turn boundaries come from VAD and the buffer only
            # wants finals, so there is nothing here to keep.
            return

        if isinstance(frame, TranscriptionFrame):
            text = (frame.text or "").strip()
            if text:
                self._buffer.append(text)
            if self._awaiting_transcript and self._buffer:
                self._awaiting_transcript = False
                await self._start_turn()
            else:
                self._arm_fallback()
            return

        if isinstance(frame, UserStoppedSpeakingFrame):
            self._end_of_turn_signal_seen = True
            await self.push_frame(frame, direction)
            if self._buffer:
                await self._start_turn()
            else:
                # Transcript hasn't caught up yet — fire when it arrives.
                self._awaiting_transcript = True
            return

        await self.push_frame(frame, direction)

    async def _cancel_in_flight_turn(self) -> None:
        """The user started talking again, so whatever we were about to say is
        already stale. Abandon it rather than letting it queue up and surface
        mid-sentence later.

        Nothing is half-written by this: `ConversationRunner.advance` persists
        the turn in a single `save_turn` after the LLM calls resolve, so a
        cancellation either lands before that (nothing written) or after it
        (a complete turn).

        **Whether the user's words go with it depends on why we're here**, and
        getting that wrong loses half a sentence:

        - The agent had already started speaking. This is a real interruption —
          the user is talking over an answer they have heard the start of, so
          they are correcting or redirecting, and their new utterance carries
          the intent. Drop what the cancelled turn was holding.

        - The agent had said nothing yet. Then this is not an interruption at
          all: VAD called the end of a turn after 0.8s of silence and the user
          was simply pausing mid-sentence — which people do constantly on an
          open question like "what accommodations would help?". Their earlier
          words go back to the front of the buffer, so the turn that eventually
          runs sees the whole sentence instead of its tail. Dropping them meant
          the agent answered "be really helpful if that can be considered",
          having never heard "It would"."""
        self._awaiting_transcript = False
        self._cancel_fallback()
        if self._turn is None or self._turn.done():
            self._in_flight_text = ""
            return
        self._turn.cancel()
        try:
            await self._turn
        except (asyncio.CancelledError, Exception):
            pass

        if self._in_flight_text and not self._reply_started:
            self._buffer.insert(0, self._in_flight_text)
            logger.info(
                "user paused mid-sentence rather than finishing; keeping %r",
                self._in_flight_text,
            )
        else:
            logger.info("cancelled in-flight turn: user talked over the reply")
        self._in_flight_text = ""

    def _arm_fallback(self) -> None:
        """Only ever armed before the first end-of-turn signal of the session.

        Deepgram's `utterance_end_ms` is longer than the VAD stop threshold, so
        a final transcript regularly arrives *after* the turn it belongs to has
        already run. Arming the timer on that trailing final meant the bot
        replied a second time, seconds later, to a fragment of an utterance it
        had already answered — which on a live call sounds like the bot talking
        to itself. The net exists to catch a pipeline assembled without a turn
        processor, and one UserStoppedSpeakingFrame rules that out for good."""
        if self._end_of_turn_signal_seen:
            return
        if self._fallback is not None:
            self._fallback.cancel()
        self._fallback = asyncio.create_task(self._fallback_turn())

    def _cancel_fallback(self) -> None:
        if self._fallback is not None:
            self._fallback.cancel()
            self._fallback = None

    async def _fallback_turn(self) -> None:
        try:
            await asyncio.sleep(self._fallback_seconds)
        except asyncio.CancelledError:
            return
        if self._buffer:
            logger.warning(
                "no end-of-turn signal after %.1fs — running the turn anyway. "
                "Is a turn processor missing from the pipeline?",
                self._fallback_seconds,
            )
            await self._start_turn()

    async def _start_turn(self) -> None:
        # Cancel *before* reading the buffer, not after: a cancelled turn can
        # hand its words back (see `_cancel_in_flight_turn`), and they have to
        # be in the buffer before we take a snapshot of it or they are lost
        # exactly the way they were being lost before.
        self._cancel_fallback()
        await self._cancel_in_flight_turn()

        user_text = " ".join(self._buffer).strip()
        self._buffer.clear()
        if not user_text:
            return
        self._in_flight_text = user_text
        self._reply_started = False
        self._turn = asyncio.create_task(self._run_turn(user_text))

    async def _run_turn(self, user_text: str) -> None:
        await self.push_frame(LLMFullResponseStartFrame())

        async def speak(chunk: str) -> None:
            # The moment the agent has committed to saying something, a later
            # cancellation becomes a genuine interruption rather than a
            # premature end-of-turn.
            self._reply_started = True
            await self.push_frame(TextFrame(chunk))

        try:
            outcome = await self._runner.advance(
                self._conversation_id, user_text, on_reply_chunk=speak
            )
        except asyncio.CancelledError:
            await self.push_frame(LLMFullResponseEndFrame())
            raise
        except ConcurrentModificationError:
            # Another writer advanced this conversation first. Recover by
            # asking again rather than crashing the pipeline and dropping the
            # call.
            logger.warning("voice turn lost a concurrency race; re-prompting")
            await self.push_frame(LLMFullResponseEndFrame())
            await self.push_frame(TTSSpeakFrame("Sorry, could you say that again?"))
            return
        except Exception:
            # A crashed processor takes the whole call down with it, so nothing
            # is allowed to escape. State is durable in Postgres either way.
            logger.exception("voice turn failed")
            await self.push_frame(LLMFullResponseEndFrame())
            await self.push_frame(
                TTSSpeakFrame("Sorry, I'm having trouble just now. Could you say that again?")
            )
            return

        await self.push_frame(LLMFullResponseEndFrame())

        if outcome.is_complete:
            # Let the closing line finish playing before tearing the call down.
            await self.push_frame(EndWorkerFrame(), FrameDirection.UPSTREAM)
