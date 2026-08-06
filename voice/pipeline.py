from __future__ import annotations

from uuid import UUID

from django.conf import settings
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.services.deepgram.stt import DeepgramSTTService, DeepgramSTTSettings
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.turns.user_turn_processor import UserTurnProcessor
from pipecat.transports.base_transport import BaseTransport

from engine.conversation import ConversationRunner
from engine.workflow import DEFAULT_LANGUAGE
from knowledge_pgvector.store import PgVectorKnowledgeBase
from llm_providers.factory import get_llm_provider
from persistence_django.store import DjangoPersistenceStore
from voice.engine_processor import ConversationEngineProcessor


def build_pipeline_worker(
    transport: BaseTransport, conversation_id: UUID, language: str = DEFAULT_LANGUAGE
) -> PipelineWorker:
    """One pipeline per call.

    Deepgram and ElevenLabs are reached through pipecat's own service classes
    rather than an in-house `VoiceProvider` interface — pipecat *is* the vendor
    abstraction here, and swapping either is a one-line change. Writing another
    interface on top would be an abstraction with one implementation.

    Note what is absent: there is no LLM service in this pipeline. A stock
    pipecat bot puts one between the context aggregator and TTS, and that LLM
    decides what to say next. Here `ConversationEngineProcessor` occupies that
    position, so the decision belongs to `TurnEngine` and the conversation is
    identical to the one the text adapter runs."""
    stt = DeepgramSTTService(
        api_key=settings.DEEPGRAM_API_KEY,
        settings=_deepgram_settings(language),
    )
    tts = ElevenLabsTTSService(
        api_key=settings.ELEVENLABS_API_KEY,
        settings=ElevenLabsTTSService.Settings(
            voice=settings.ELEVENLABS_VOICE_ID,
            model=settings.ELEVENLABS_MODEL,
        ),
    )
    # Decides where a user's turn ends. Without it nothing in the pipeline ever
    # emits UserStartedSpeakingFrame / UserStoppedSpeakingFrame — the transport
    # only emits the VAD-level frames — so the engine processor would wait
    # forever and the bot would transcribe without ever replying.
    #
    # Its default stop strategy is a smart-turn model rather than a silence
    # timer: it judges whether the utterance *sounds* finished. That is the
    # right trade for this workflow, where someone working out a date pauses
    # mid-sentence ("I'll be back on... the fifteenth") and a pure silence
    # threshold has to choose between cutting them off and feeling sluggish.
    user_turn = UserTurnProcessor()

    engine_processor = ConversationEngineProcessor(
        runner=ConversationRunner(
            store=DjangoPersistenceStore(),
            llm=get_llm_provider(),
            knowledge=PgVectorKnowledgeBase(),
        ),
        conversation_id=conversation_id,
        fallback_seconds=settings.VOICE_TURN_FALLBACK_SECS,
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_turn,
            engine_processor,
            tts,
            transport.output(),
        ]
    )

    # Metrics on: pipecat reports time-to-first-byte per service, which is the
    # only way to tell whether a sluggish turn is STT, the LLM, or TTS.
    return PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )


def _deepgram_settings(language: str = DEFAULT_LANGUAGE) -> DeepgramSTTSettings:
    """`endpointing` controls how quickly Deepgram finalises a transcript.

    It is deliberately short. Turn boundaries are decided by VAD, not by these
    finals — `ConversationEngineProcessor` accumulates transcripts and runs a
    turn only when the user actually stops speaking — so finalising eagerly
    just gets text to the engine sooner without fragmenting the turn. 100
    rather than 300 is Deepgram's recommendation for code-switching.

    If the agent feels like it cuts in early, the setting to change is the
    VAD's stop threshold in `build_vad_analyzer`, not these."""
    return DeepgramSTTSettings(
        model=settings.DEEPGRAM_MODEL,
        language=deepgram_language(language),
        smart_format=True,
        punctuate=True,
        interim_results=True,
        endpointing=100,
        utterance_end_ms=1200,
    )


MULTILINGUAL = "multi"
"""Deepgram's code-switching mode, and what this pipeline uses by default.

This is what makes mid-call language switching work: pinning STT to the
language the conversation started in means a caller who answers in the other
language is transcribed as *garbage*, not merely answered in the wrong
language, and the engine extracts nothing from the noise. Deepgram is
configured once when the pipeline is built, so unlike the prompt (rebuilt
every turn) it cannot adapt mid-call — `multi` on nova-3 switches within an
utterance instead.

Set `DEEPGRAM_LANGUAGE_MODE=fixed` to pin it, for a genuinely single-language
deployment that wants the small accuracy edge of a dedicated model."""

_DEEPGRAM_LANGUAGES = {"en": "en-US", "es": "es"}
"""Conversation language -> Deepgram language code, for pinned mode.

Deepgram wants a locale for English and a bare code for Spanish. An unmapped
language is passed through unchanged: Deepgram rejects a code it does not know,
which is a better failure than silently transcribing the wrong language."""


def deepgram_language(language: str) -> str:
    if settings.DEEPGRAM_LANGUAGE_MODE != "fixed":
        return MULTILINGUAL
    return _DEEPGRAM_LANGUAGES.get(language, language)


def build_vad_analyzer() -> SileroVADAnalyzer:
    """VAD decides where a turn ends, so `stop_secs` is the single setting that
    most affects how the call feels.

    Silero's default is 0.2s, which is far too eager here: this workflow asks
    for dates and explanations, and someone working one out ("I'll be back
    on... the 15th") pauses for longer than that mid-sentence. At the default
    the agent treats the pause as the end of the turn and starts answering
    while the employee is still talking. `VOICE_VAD_STOP_SECS` raises it.

    The cost of raising it is latency — every reply waits this long after the
    user genuinely finishes — so it is a direct trade against responsiveness."""
    return SileroVADAnalyzer(
        params=VADParams(stop_secs=settings.VOICE_VAD_STOP_SECS)
    )
