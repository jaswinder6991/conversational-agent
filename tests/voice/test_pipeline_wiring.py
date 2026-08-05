from __future__ import annotations

from uuid import uuid4

import pytest

pytestmark = pytest.mark.django_db


def _stage_names(worker) -> list[str]:
    inner = next(
        p for p in worker._pipeline._processors if hasattr(p, "_processors")
    )
    return [type(p).__name__ for p in inner._processors]


def _build_worker(language: str = "en"):
    from pipecat.transports.base_transport import TransportParams
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

    from voice.pipeline import build_pipeline_worker, build_vad_analyzer

    transport = SmallWebRTCTransport(
        webrtc_connection=SmallWebRTCConnection(),
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=build_vad_analyzer(),
        ),
    )
    return build_pipeline_worker(transport, uuid4(), language=language)


@pytest.fixture
def worker(settings, monkeypatch):
    """Builds the real pipeline. Nothing connects and no audio flows, so no
    vendor credentials are needed — the services are only constructed."""
    settings.DEEPGRAM_API_KEY = "test"
    settings.ELEVENLABS_API_KEY = "test"
    settings.OPENROUTER_API_KEY = "test"
    return _build_worker()


def test_pipeline_has_a_stage_that_ends_user_turns(worker):
    """The regression this exists for: `ConversationEngineProcessor` waits for
    `UserStoppedSpeakingFrame` before running a turn, but nothing in the
    pipeline emitted one — the transport only emits the VAD-level frames, and
    `UserStoppedSpeakingFrame` comes from `UserTurnProcessor`, which was
    missing. The bot transcribed happily and never once replied.

    The unit tests all passed, because they synthesise that frame themselves.
    Asserting the frame arrives is not the same as asserting something produces
    it, so this checks the pipeline is actually assembled to deliver it."""
    assert "UserTurnProcessor" in _stage_names(worker)


def test_turn_processor_sits_between_stt_and_the_engine(worker):
    """It needs transcripts to decide a turn has ended, and the engine needs its
    output, so the order is not incidental."""
    names = _stage_names(worker)
    assert names.index("DeepgramSTTService") < names.index("UserTurnProcessor")
    assert names.index("UserTurnProcessor") < names.index("ConversationEngineProcessor")


def test_engine_replaces_the_llm_service(worker):
    """No LLM service in the pipeline: the engine decides what to say, not a
    stock pipecat LLM stage."""
    names = _stage_names(worker)
    assert "ConversationEngineProcessor" in names
    assert not any(name.endswith("LLMService") for name in names)
    assert names.index("ConversationEngineProcessor") < names.index("ElevenLabsTTSService")


def _stt_language(worker) -> str:
    """Reaches into `_settings` deliberately. pipecat exposes no public getter,
    and the alternative — trusting that the argument arrived — is exactly the
    assumption that produced the silent no-reply bug above."""
    inner = next(p for p in worker._pipeline._processors if hasattr(p, "_processors"))
    stt = next(p for p in inner._processors if type(p).__name__ == "DeepgramSTTService")
    return stt._settings.language


def test_speech_to_text_is_multilingual_by_default(settings):
    """Pinning STT to the language a call started in is what breaks mid-call
    switching, and it fails worse than it sounds: a caller greeted in English
    who answers in Spanish is transcribed as *garbage*, not merely answered in
    the wrong language, so the engine extracts nothing from the noise."""
    from voice.pipeline import deepgram_language

    settings.DEEPGRAM_LANGUAGE_MODE = "multi"
    assert deepgram_language("en") == "multi"
    assert deepgram_language("es") == "multi"


def test_pinned_mode_maps_codes_rather_than_passing_them_raw(settings):
    """A single-language deployment can still pin STT for the small accuracy
    edge a dedicated model has. Deepgram wants a locale for English and a bare
    code for Spanish; an unmapped language is passed through so Deepgram
    rejects it loudly, rather than being silently replaced with English and
    transcribing the wrong language into a record nobody re-reads."""
    from voice.pipeline import deepgram_language

    settings.DEEPGRAM_LANGUAGE_MODE = "fixed"
    assert deepgram_language("en") == "en-US"
    assert deepgram_language("es") == "es"
    assert deepgram_language("pt-BR") == "pt-BR"


def test_the_conversation_language_reaches_the_pipeline(settings):
    """The language is read from the conversation *before* the pipeline is
    built (`voice/session.py::load_greeting_and_language`), because Deepgram is
    configured once per call rather than per turn. Nothing else asserts that
    plumbing, and the last time a value silently failed to reach this pipeline
    the bot transcribed and never replied.

    Asserted in pinned mode because that is the mode where the value is still
    visible on the STT service; in multilingual mode it is deliberately not,
    which is the point of the mode."""
    settings.DEEPGRAM_API_KEY = "test"
    settings.ELEVENLABS_API_KEY = "test"
    settings.OPENROUTER_API_KEY = "test"
    settings.DEEPGRAM_LANGUAGE_MODE = "fixed"

    assert _stt_language(_build_worker("es")) == "es"
    assert _stt_language(_build_worker("en")) == "en-US"
