"""Running one voice call, independent of how the connection was obtained.

Two things produce a `SmallWebRTCConnection`: the async Django signalling view
in `voice/server.py` (the app's own voice UI) and pipecat's development runner
via `voice/bot.py` (the debugging playground). Both hand it here, so there is
exactly one definition of what a call *is* — same transport parameters, same
greeting, same teardown.

Assumes Django is already configured; the callers own that.
"""

from __future__ import annotations

import logging
from uuid import UUID

from asgiref.sync import sync_to_async
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.runner import PipelineRunner
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

from persistence_django.models import Conversation
from voice.pipeline import build_pipeline_worker, build_vad_analyzer

logger = logging.getLogger(__name__)


async def load_greeting_and_language(conversation_id: UUID) -> tuple[str, str]:
    """The greeting is already the first stored message — the same one the chat
    adapter renders. Speaking it rather than generating a new one is what makes
    a voice call and a chat session the same conversation.

    The language comes back with it because the greeting is the one thing that
    cannot adapt to the caller: it is spoken before they have said anything.
    Everything after it follows whatever language they actually use."""

    @sync_to_async(thread_sensitive=True)
    def _read() -> tuple[str, str]:
        row = Conversation.objects.get(id=conversation_id)
        message = row.messages.filter(role="agent").order_by("created_at", "id").first()
        greeting = message.content if message else "Hello, thanks for taking this call."
        return greeting, (row.context or {}).get("language", "en")

    return await _read()


async def run_call(
    connection: SmallWebRTCConnection,
    conversation_id: UUID,
    *,
    handle_sigint: bool = False,
) -> None:
    """Serve one call to completion. Returns when the caller hangs up.

    `handle_sigint` is False by default because the common case is now running
    inside the web server, where uvicorn owns the signal handlers and a pipecat
    runner installing its own would swallow Ctrl-C for the whole app. The
    standalone bot passes True.
    """
    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=build_vad_analyzer(),
        ),
    )

    greeting, language = await load_greeting_and_language(conversation_id)
    logger.info("conversation %s: call starting, greeting in %r", conversation_id, language)
    worker = build_pipeline_worker(transport, conversation_id, language=language)

    @transport.event_handler("on_client_connected")
    async def _on_connected(_transport, _client):
        logger.info("conversation %s: client connected", conversation_id)
        await worker.queue_frames([TTSSpeakFrame(greeting)])

    @transport.event_handler("on_client_disconnected")
    async def _on_disconnected(_transport, _client):
        logger.info("conversation %s: client disconnected", conversation_id)
        await worker.cancel()

    await PipelineRunner(handle_sigint=handle_sigint).run(worker)
    logger.info("conversation %s: call ended", conversation_id)
