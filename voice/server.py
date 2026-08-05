"""WebRTC signalling for the app's own voice UI.

This is what lets voice be part of the application rather than a separate
process you have to be told to start. The browser posts an SDP offer here with
the conversation it wants to join; this answers it and runs the call.

It is deliberately thin. `SmallWebRTCRequestHandler` is pipecat's own — the
same class its development runner uses — so nothing about peer connections,
ICE or SDP is reimplemented here. What this adds is the one thing the runner
cannot know: *which conversation* the call belongs to, taken from
`request_data` rather than from a command-line argument.
"""

from __future__ import annotations

import logging
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pydantic import BaseModel

from voice.session import run_call

logger = logging.getLogger(__name__)

router = APIRouter()

# One handler for the process: it owns the map of live peer connections, so a
# renegotiation for an existing `pc_id` has to reach the same instance.
_handler = SmallWebRTCRequestHandler()


class OfferRequest(BaseModel):
    """The browser's offer.

    `conversation_id` is the whole reason this endpoint exists instead of
    pipecat's. The conversation is created over HTTP *before* the call starts,
    so the transcript panel can be showing the greeting while the microphone
    permission prompt is still up, and so conversation creation stays in one
    place (`chat.views.new_conversation`) rather than being duplicated here.
    """

    sdp: str
    type: str
    pc_id: str | None = None
    restart_pc: bool = False
    conversation_id: str


@router.post("/api/offer")
async def offer(request: OfferRequest, background_tasks: BackgroundTasks):
    try:
        conversation_id = UUID(request.conversation_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="conversation_id is not a UUID")

    if not await _conversation_exists(conversation_id):
        raise HTTPException(status_code=404, detail="no such conversation")

    async def start(connection: SmallWebRTCConnection) -> None:
        # Backgrounded: this returns as soon as the call is *scheduled*, so the
        # SDP answer reaches the browser immediately. Awaiting `run_call` here
        # would hold the HTTP response open for the length of the call, and the
        # browser would never get the answer needed to connect in the first
        # place.
        background_tasks.add_task(_run_and_log, connection, conversation_id)

    answer = await _handler.handle_web_request(
        request=SmallWebRTCRequest(
            sdp=request.sdp,
            type=request.type,
            pc_id=request.pc_id,
            restart_pc=request.restart_pc,
        ),
        webrtc_connection_callback=start,
    )
    return answer


async def _run_and_log(connection: SmallWebRTCConnection, conversation_id: UUID) -> None:
    """A call that raises must not take the web server down with it."""
    try:
        await run_call(connection, conversation_id)
    except Exception:
        logger.exception("voice call for conversation %s ended badly", conversation_id)


async def _conversation_exists(conversation_id: UUID) -> bool:
    from asgiref.sync import sync_to_async

    from persistence_django.models import Conversation

    return await sync_to_async(
        Conversation.objects.filter(id=conversation_id).exists, thread_sensitive=True
    )()
