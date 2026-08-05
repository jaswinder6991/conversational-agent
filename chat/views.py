from __future__ import annotations

import json
from urllib.parse import urlencode

from asgiref.sync import async_to_sync
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render

from chat.forms import TurnForm
from engine.conversation import ConversationRunner
from engine.persistence import ConcurrentModificationError
from engine.registry import registry
from engine.state import ConversationState, Message
from engine.turn import TurnEngine
from llm_providers.factory import get_llm_provider
from persistence_django.models import Conversation
from persistence_django.store import DjangoPersistenceStore

DEFAULT_WORKFLOW_NAME = "employee_return_v1"

# pipecat's development runner owns this port; the landing page links to it so
# a reviewer doesn't have to be told the number separately.
VOICE_URL = "http://localhost:7860"


# Query params allowed into ConversationState.context, and nothing else.
#
# An allow-list rather than "copy request.GET": context values are formatted
# into the opening message and therefore land in the transcript, so a
# pass-through would make this a URL-controlled prompt-injection surface on the
# one endpoint a reviewer clicks. Adding a workflow means adding its keys here.
SEED_CONTEXT_PARAMS = (
    "language",
    # employee_return
    "expected_return_date",
    # internal_mobility
    "current_location",
    "new_location",
)


# The demo employee, fixed. Every conversation started from the landing page is
# about the same person with the same dates, so a reviewer comparing a chat run
# against a voice run, or English against Spanish, is comparing the agent's
# behaviour rather than two different scenarios. The URL parameters still
# override all of it (see `new_conversation`) — this is just the default.
#
# It is also a fourth place encoding per-workflow knowledge of what belongs in
# `context`, alongside SEED_CONTEXT_PARAMS above, `seed_demo_conversation` and
# `voice/bot.py`. That is a real rough edge, caused by `context` being an
# untyped dict that nothing can introspect; a `context_model` on
# WorkflowDefinition would collapse all four. See the README's improvements.
# internal_mobility genuinely cannot do without its two: its opening message
# interpolates them, so a link that omits them raises KeyError before the
# conversation exists.
DEMO_EMPLOYEE = "David"
DEMO_SEEDS = {
    "employee_return_v1": {"expected_return_date": "2026-09-01"},
    "internal_mobility_v1": {"current_location": "Berlin", "new_location": "Lisbon"},
}

LANGUAGE_NAMES = {"en": "English", "es": "Español"}


def _workflow_cards() -> list[dict]:
    """Built from the registry, not a hardcoded list.

    A workflow's supported languages are the keys of its `opening_messages`, so
    a workflow that adds a language appears here with it automatically, and
    registering a third workflow puts it on this page with no edit here.

    Both surfaces get a link rather than chat getting a link and voice getting
    a command to copy: `?surface=voice` sends the same creation path to the
    voice UI instead of the chat one.
    """
    cards = []
    for name in registry.names():
        workflow = registry.get(name)
        base = {"workflow": name, "employee_name": DEMO_EMPLOYEE, **DEMO_SEEDS.get(name, {})}
        cards.append(
            {
                "name": name,
                "title": name.removesuffix("_v1").replace("_", " ").capitalize(),
                "objective": workflow.objective,
                "slot_count": len(workflow.slots),
                "languages": [
                    {
                        "code": code,
                        "label": LANGUAGE_NAMES.get(code, code),
                        "chat_url": f"/chat/new/?{urlencode({**base, 'language': code})}",
                        "voice_url": f"/chat/new/?{urlencode({**base, 'language': code, 'surface': 'voice'})}",
                    }
                    for code in workflow.opening_messages
                ],
            }
        )
    return cards


def home(request):
    """The only URL a reviewer needs to be given.

    Every entry point is reachable from here: both workflows, both languages,
    chat and voice, and the admin. Deliberately read-only — `/` used to redirect
    to `/chat/new/`, so opening the root URL created a conversation as a side
    effect."""
    recent = Conversation.objects.order_by("-created_at")[:8]
    return render(
        request,
        "chat/home.html",
        {
            "workflows": _workflow_cards(),
            "recent": recent,
            "employee": DEMO_EMPLOYEE,
        },
    )


def new_conversation(request):
    """GET /chat/new/?workflow=...&employee_name=...&<seed context>
    — seeds a conversation and redirects to it.

    This models the proactive-outreach flow: HR already knows who it's talking
    to, and knows whatever the system of record already holds, so all of it is
    seed context rather than something to ask about. For employee_return that
    means `expected_return_date` (without it `return_status` can only ever
    resolve to 'scheduled' or 'unknown', never 'delayed', since there is
    nothing to compare a revised date against); for internal_mobility it means
    the employee's current location and the one being opened.

    `language` selects the conversation language — try `?language=es`."""
    workflow_name = request.GET.get("workflow", DEFAULT_WORKFLOW_NAME)
    employee_name = request.GET.get("employee_name", "Alex")
    workflow = registry.get(workflow_name)

    engine = TurnEngine(llm=get_llm_provider())
    store = DjangoPersistenceStore()

    context = {"employee_name": employee_name}
    for param in SEED_CONTEXT_PARAMS:
        value = request.GET.get(param)
        if value:
            context[param] = value
    state = ConversationState(workflow_name=workflow.name, context=context)
    outcome = engine.start(state, workflow)

    async_to_sync(store.create_conversation)(
        outcome.new_state, Message(role="agent", content=outcome.agent_message)
    )
    # One creation path, two destinations. A voice call needs a conversation to
    # exist *before* it can be dialled — the greeting has to be written down for
    # the bot to speak it and for the transcript panel to show it — so voice
    # starts here too rather than creating its own.
    route = "chat:voice" if request.GET.get("surface") == "voice" else "chat:conversation"
    return redirect(route, conversation_id=outcome.new_state.conversation_id)


def transcript_json(request, conversation_id):
    """The voice UI's window into the conversation.

    It polls this rather than reading anything out of the audio pipeline, and
    that is the point: every turn is already persisted by `ConversationRunner`
    before the agent finishes speaking it, so the database is a complete and
    current view of the call. A transcript panel fed from Postgres is the same
    panel for chat and for voice, needs no RTVI plumbing, and demonstrates the
    property the whole architecture rests on — voice and text are one
    conversation, not two that resemble each other.
    """
    row = get_object_or_404(Conversation, id=conversation_id)
    store = DjangoPersistenceStore()
    return JsonResponse(
        {
            "turn_index": row.turn_index,
            "is_complete": row.is_complete,
            "language": (row.context or {}).get("language", "en"),
            "messages": [
                {"role": message.role, "content": message.content}
                for message in async_to_sync(store.load_transcript)(row.id)
            ],
            "structured_output": row.structured_output or None,
        }
    )


def voice_call(request, conversation_id):
    """The voice UI. Serves the page; the call itself is WebRTC to
    `/api/offer`, which is FastAPI and lives outside Django (`voice/server.py`),
    because pipecat's WebRTC pieces are built on it."""
    row = get_object_or_404(Conversation, id=conversation_id)
    return render(
        request,
        "chat/voice.html",
        {"conversation": row, "language": (row.context or {}).get("language", "en")},
    )


def _render_context(store: DjangoPersistenceStore, row: Conversation) -> dict:
    """Everything both render paths need, built once.

    The unbound `TurnForm` is the important part: it carries the *post-advance*
    `turn_index`, which is what makes the next submission valid. Rebuilding it
    from a stale row would leave the client posting an index the guard below
    rejects — and rejection is silent by design, so the symptom would be
    messages that simply vanish."""
    return {
        "conversation": row,
        "transcript": async_to_sync(store.load_transcript)(row.id),
        "form": TurnForm(initial={"turn_index": row.turn_index}),
        "structured_output_json": (
            json.dumps(row.structured_output, indent=2) if row.structured_output else None
        ),
    }


def conversation_detail(request, conversation_id):
    """GET renders the conversation; POST advances it by one turn.

    Two response shapes, one code path. HTMX posts the same form to the same
    URL and gets back just the conversation fragment, which it swaps in place —
    no reload, and the composer keeps focus. Without the `HX-Request` header
    (JavaScript off, or curl) the view falls back to POST -> redirect -> GET
    and the page still works. That is progressive enhancement rather than a
    JS-only path: the fragment is the same template the full page includes, so
    the two cannot drift.

    The engine and store are async (they have to be, for the voice pipeline);
    these views stay sync and bridge with async_to_sync. The Django ORM calls
    underneath are pushed back onto a worker thread by the store itself, so
    they never run inside the event loop."""
    store = DjangoPersistenceStore()
    row = get_object_or_404(Conversation, id=conversation_id)

    if request.method == "POST":
        form = TurnForm(request.POST)
        submitted_turn_matches = form.is_valid() and form.cleaned_data["turn_index"] == row.turn_index
        if not row.is_complete and submitted_turn_matches:
            runner = ConversationRunner(store=store, llm=get_llm_provider())
            try:
                async_to_sync(runner.advance)(conversation_id, form.cleaned_data["message"])
            except ConcurrentModificationError:
                # The form's turn_index guard is check-then-act: two submissions
                # racing can both pass it, and only one may land. The store is
                # the real arbiter — losing that race is not an error, it just
                # means someone else already advanced this conversation. Fall
                # through and re-render whatever the winner produced.
                pass
        # Stale/duplicate submissions (turn_index mismatch, already complete)
        # fall straight through and just re-render current state — no error, no
        # double-processing.
        if request.headers.get("HX-Request"):
            row.refresh_from_db()
            return render(request, "chat/_conversation.html", _render_context(store, row))
        return redirect("chat:conversation", conversation_id=conversation_id)

    row.refresh_from_db()
    return render(request, "chat/conversation.html", _render_context(store, row))
