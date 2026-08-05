"""Voice bot entrypoint: one process per call.

Run with:

    python -m voice.bot --conversation-id <uuid>

then open the printed URL and talk. Create the conversation first with
`manage.py seed_demo_conversation`, or pass `--employee-name` to have this
create one.

Why a separate process rather than a Django view: a voice call is a long-lived
media session, not a request/response cycle. That makes the scaling unit a
*process per concurrent call* rather than a worker per in-flight request — the
real cost of owning the media pipeline instead of renting it. What keeps that
affordable is that the bot holds no conversation state of its own: everything
durable lives in Postgres after each turn (see `ConversationRunner`), so a bot
that dies mid-call loses the audio session, not the conversation.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from uuid import UUID

import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")


# Importing the package installs the nltk import-guard workaround pipecat needs.
import voice  # noqa: F401

django.setup()

from asgiref.sync import sync_to_async  # noqa: E402
from django.conf import settings  # noqa: E402
from pipecat.frames.frames import TTSSpeakFrame  # noqa: E402
from pipecat.pipeline.runner import PipelineRunner  # noqa: E402
from pipecat.runner.run import main as runner_main  # noqa: E402
from pipecat.transports.base_transport import TransportParams  # noqa: E402
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport  # noqa: E402

from engine.registry import registry  # noqa: E402
from engine.state import ConversationState, Message  # noqa: E402
from engine.turn import TurnEngine  # noqa: E402
from llm_providers.factory import get_llm_provider  # noqa: E402
from persistence_django.models import Conversation  # noqa: E402
from persistence_django.store import DjangoPersistenceStore  # noqa: E402
from voice.pipeline import build_pipeline_worker, build_vad_analyzer  # noqa: E402
import workflows.employee_return.definition  # noqa: F401,E402  (registers the workflow)
import workflows.internal_mobility.definition  # noqa: F401,E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("voice.bot")

DEFAULT_WORKFLOW = "employee_return_v1"

_CONVERSATION_ID: UUID | None = None
"""Resolved in main() before the runner starts; read by bot() when a browser
connects. The runner owns its own argument parsing and gives bot() no place to
pass this through."""


async def create_conversation(
    workflow_name: str,
    employee_name: str,
    language: str,
    expected_return_date: str | None,
    current_location: str,
    new_location: str,
) -> UUID:
    workflow = registry.get(workflow_name)
    context = {"employee_name": employee_name, "language": language}
    if workflow.name == "internal_mobility_v1":
        context["current_location"] = current_location
        context["new_location"] = new_location
    elif expected_return_date:
        context["expected_return_date"] = expected_return_date

    state = ConversationState(workflow_name=workflow.name, context=context)
    outcome = TurnEngine(llm=get_llm_provider()).start(state, workflow)
    await DjangoPersistenceStore().create_conversation(
        outcome.new_state, Message(role="agent", content=outcome.agent_message)
    )
    return outcome.new_state.conversation_id


async def load_greeting_and_language(conversation_id: UUID) -> tuple[str, str]:
    """The greeting is already the first stored message — the same one the chat
    adapter renders. Speaking it here rather than generating a new one is what
    makes a voice call and a chat session the same conversation.

    The language comes back with it because Deepgram is configured per
    pipeline, before any turn runs, so it has to be known before the pipeline
    is built rather than read off state mid-call."""

    @sync_to_async(thread_sensitive=True)
    def _read() -> tuple[str, str]:
        row = Conversation.objects.get(id=conversation_id)
        message = row.messages.filter(role="agent").order_by("created_at", "id").first()
        greeting = message.content if message else "Hello, thanks for taking this call."
        return greeting, (row.context or {}).get("language", "en")

    return await _read()


async def bot(runner_args) -> None:
    """Entrypoint pipecat's development runner discovers and calls once a
    browser connects. One invocation == one call."""
    conversation_id = _CONVERSATION_ID
    transport = SmallWebRTCTransport(
        webrtc_connection=runner_args.webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=build_vad_analyzer(),
        ),
    )

    greeting, language = await load_greeting_and_language(conversation_id)
    # The conversation owns its language, not the command line: continuing an
    # existing conversation ignores --language rather than half-switching it
    # (the greeting was already written and stored in the original language).
    # Logged because a silent mismatch between what you typed and what the call
    # speaks is baffling to debug live.
    logger.info("conversation %s runs in %r", conversation_id, language)
    worker = build_pipeline_worker(transport, conversation_id, language=language)

    @transport.event_handler("on_client_connected")
    async def _on_connected(_transport, _client):
        logger.info("client connected; speaking greeting for %s", conversation_id)
        await worker.queue_frames([TTSSpeakFrame(greeting)])

    @transport.event_handler("on_client_disconnected")
    async def _on_disconnected(_transport, _client):
        logger.info("client disconnected")
        await worker.cancel()

    await PipelineRunner(handle_sigint=True).run(worker)


RUNNER_PORT = 7860


def _require_free_port(port: int = RUNNER_PORT) -> None:
    """A call is one process, and the previous one does not always die.

    pipecat's runner reports this as `[Errno 48] error while attempting to bind`
    after a page of startup logging, which reads like a crash rather than "the
    last bot is still running". Worse, a browser tab left open holds the old
    session alive and makes it ignore SIGTERM, so the obvious fix looks like it
    failed."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            sys.exit(
                f"port {port} is already in use — an earlier voice bot is probably still "
                f"running.\nClose any open playground tab, then:  lsof -ti:{port} | xargs kill -9"
            )


def _require_keys() -> None:
    missing = [
        name
        for name, value in (
            ("DEEPGRAM_API_KEY", settings.DEEPGRAM_API_KEY),
            ("ELEVENLABS_API_KEY", settings.ELEVENLABS_API_KEY),
            ("OPENROUTER_API_KEY", settings.OPENROUTER_API_KEY),
        )
        if not value
    ]
    if missing:
        sys.exit(f"missing required environment variables: {', '.join(missing)}")


def main() -> None:
    global _CONVERSATION_ID

    parser = argparse.ArgumentParser(description="Run one voice conversation.")
    parser.add_argument("--conversation-id", help="UUID of an existing conversation to continue.")
    parser.add_argument("--workflow", default=DEFAULT_WORKFLOW, help="Workflow to start.")
    parser.add_argument("--employee-name", default="David", help="Used only when creating a new conversation.")
    parser.add_argument("--language", default="en", help="Conversation language: 'en' or 'es'.")
    parser.add_argument("--expected-return-date", default=None, help="employee_return only. ISO date, enables 'delayed' status.")
    parser.add_argument("--current-location", default="Berlin", help="internal_mobility only.")
    parser.add_argument("--new-location", default="Lisbon", help="internal_mobility only.")
    # Parsed here and stashed rather than threaded through: pipecat's runner
    # owns the argument parser and calls bot() with its own arguments object.
    args, _ = parser.parse_known_args()

    _require_keys()
    _require_free_port()

    if args.conversation_id:
        _CONVERSATION_ID = UUID(args.conversation_id)
    else:
        _CONVERSATION_ID = asyncio.run(
            create_conversation(
                args.workflow,
                args.employee_name,
                args.language,
                args.expected_return_date,
                args.current_location,
                args.new_location,
            )
        )
        logger.info("created conversation %s", _CONVERSATION_ID)

    logger.info(
        "conversation %s — transcript, events and structured output land in Postgres",
        _CONVERSATION_ID,
    )
    logger.info("open the printed URL, allow the microphone, and talk")
    runner_main(parser)


if __name__ == "__main__":
    main()
