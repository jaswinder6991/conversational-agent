"""WebRTC signalling for the app's own voice UI: one async Django view.

The browser posts an SDP offer here with the conversation it wants to join;
this answers it and runs the call as a task on the server's event loop. The
conversation is created over HTTP *before* the call starts (see
`chat.views.new_conversation`), so the transcript panel can already be showing
the greeting while the microphone permission prompt is still up.

pipecat's WebRTC machinery is used directly (`SmallWebRTCConnection`); nothing
about peer connections, ICE or SDP is reimplemented here. The voice UI sends
one complete offer per call and never renegotiates, so no per-connection
bookkeeping is needed either.

pipecat is imported lazily, inside the view: the text path and every
`manage.py` command import this module via the URLconf, and none of them
should pay for (or require) the media stack.
"""

from __future__ import annotations

import asyncio
import json
import logging
from uuid import UUID

from django.http import HttpRequest, HttpResponseNotAllowed, JsonResponse
from django.views.decorators.csrf import csrf_exempt

logger = logging.getLogger(__name__)


# CSRF-exempt: the endpoint carries no cookies and mutates nothing — it starts
# a media session for a conversation id the caller already has to know.
@csrf_exempt
async def offer(request: HttpRequest):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    try:
        payload = json.loads(request.body)
        sdp = payload["sdp"]
        sdp_type = payload["type"]
        conversation_id = UUID(str(payload["conversation_id"]))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return JsonResponse(
            {"detail": "expected JSON with sdp, type and a UUID conversation_id"},
            status=400,
        )

    from persistence_django.models import Conversation

    if not await Conversation.objects.filter(id=conversation_id).aexists():
        return JsonResponse({"detail": "no such conversation"}, status=404)

    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    connection = SmallWebRTCConnection()
    await connection.initialize(sdp=sdp, type=sdp_type)

    # The call outlives this request: it runs on the server's event loop until
    # the caller hangs up. This is why voice needs an ASGI server — under
    # `runserver`, each request gets a throwaway event loop and the task would
    # die with it.
    task = asyncio.create_task(_run_and_log(connection, conversation_id))
    _calls.add(task)
    task.add_done_callback(_calls.discard)

    return JsonResponse(connection.get_answer())


_calls: set[asyncio.Task] = set()
"""Keeps in-flight call tasks referenced — the event loop holds tasks weakly."""


async def _run_and_log(connection, conversation_id: UUID) -> None:
    """A call that raises must not take the web server down with it."""
    from voice.session import run_call

    try:
        await run_call(connection, conversation_id)
    except Exception:
        logger.exception("voice call for conversation %s ended badly", conversation_id)
