from __future__ import annotations

import json
from urllib.parse import urlencode

from asgiref.sync import async_to_sync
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


# Seed context used by the landing page's demo links, per workflow.
#
# This is a fourth place encoding per-workflow knowledge of what belongs in
# `context` (with SEED_CONTEXT_PARAMS above, `seed_demo_conversation` and
# `voice/bot.py`), and it is here for the same reason they are: `context` is an
# untyped dict, so nothing can derive this generically. A `context_model` on
# WorkflowDefinition would collapse all four — see the README's potential
# improvements. It is *demo* data rather than platform data, which is why it
# sits in the view and not in the workflow definition.
#
# internal_mobility genuinely needs its two: its opening message interpolates
# them, so a link without them raises KeyError before the conversation starts.
DEMO_SEEDS = {
    "employee_return_v1": {"expected_return_date": "2026-09-01"},
    "internal_mobility_v1": {"current_location": "Berlin", "new_location": "Lisbon"},
}

LANGUAGE_NAMES = {"en": "English", "es": "Español"}


def _workflow_cards() -> list[dict]:
    """Built from the registry, not a hardcoded list.

    A workflow's supported languages are the keys of its `opening_messages`,
    so a workflow that adds a language appears here with it automatically. The
    same is true of the workflow itself: register a third one and it shows up
    on this page with no edit here.
    """
    cards = []
    for name in registry.names():
        workflow = registry.get(name)
        seeds = DEMO_SEEDS.get(name, {})
        query = {"workflow": name, **seeds}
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
                        "chat_url": f"/chat/new/?{urlencode({**query, 'language': code})}",
                        "voice_command": " ".join(
                            ["python -m voice.bot", f"--workflow {name}", f"--language {code}"]
                            + [f"--{k.replace('_', '-')} {v}" for k, v in seeds.items()]
                        ),
                    }
                    for code in workflow.opening_messages
                ],
            }
        )
    return cards


def home(request):
    """The only URL a reviewer needs to be given.

    Every entry point is reachable from here: both workflows on both surfaces,
    the admin, and the voice command lines. Deliberately read-only — `/` used
    to redirect to `/chat/new/`, so opening the root URL created a conversation
    as a side effect."""
    recent = Conversation.objects.order_by("-created_at")[:8]
    return render(
        request,
        "chat/home.html",
        {
            "workflows": _workflow_cards(),
            "recent": recent,
            "voice_url": VOICE_URL,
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
    return redirect("chat:conversation", conversation_id=outcome.new_state.conversation_id)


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
