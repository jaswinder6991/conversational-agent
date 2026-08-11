from __future__ import annotations

import json

from asgiref.sync import async_to_sync
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from chat.forms import TurnForm
from chat.models import TurnClaim
from engine.conversation import ConversationRunner
from engine.persistence import ConcurrentModificationError
from engine.registry import registry
from engine.state import ConversationState, Message
from engine.turn import TurnEngine
from knowledge_pgvector.store import PgVectorKnowledgeBase
from llm_providers.factory import get_llm_provider
from persistence_django.models import Conversation
from persistence_django.store import DjangoPersistenceStore
from workflows.internal_mobility.sites import CITY

DEFAULT_WORKFLOW_NAME = "employee_return_v1"


# Query params allowed into ConversationState.context, and nothing else.
# An allow-list rather than "copy request.GET": context values are formatted
# into the opening message and therefore land in the transcript, so a
# pass-through would be a URL-controlled prompt-injection surface.
SEED_CONTEXT_PARAMS = (
    "language",
    # employee_return
    "expected_return_date",
    # internal_mobility
    "city",
    "current_site",
)


# The demo employee, fixed, so a reviewer comparing chat against voice or
# English against Spanish is comparing the agent's behaviour, not two different
# scenarios. URL parameters override all of it. internal_mobility's two keys
# are required: its opening message interpolates them.
DEMO_EMPLOYEE = "David"
DEMO_SEEDS = {
    "employee_return_v1": {"expected_return_date": "2026-09-01"},
    "internal_mobility_v1": {"city": CITY, "current_site": "Zona Franca"},
}

LANGUAGE_NAMES = {"en": "English", "es": "Español"}

SLOT_STATUS_LABELS = {
    "open": "open",
    "filled": "filled",
    "needs_clarification": "needs clarification",
    "deferred": "deferred",
    "refused": "refused",
    "not_applicable": "n/a",
}


def _slot_states(row: Conversation) -> list[dict]:
    """The slot panel both conversation pages render: every slot with its
    status, value and any pending clarification, in workflow declaration order
    (the `slots` JSONB dict does not preserve order — same rule as the engine).
    """
    workflow = registry.get(row.workflow_name)
    stored = row.slots or {}
    panel = []
    for slot_def in workflow.slots:
        slot = stored.get(slot_def.name) or {}
        status = slot.get("status", "open")
        value = slot.get("value")
        if value is True:
            display = "yes"
        elif value is False:
            display = "no"
        elif value is None:
            display = ""
        else:
            display = str(value)
        panel.append(
            {
                "name": slot_def.name,
                "status": status,
                "status_label": SLOT_STATUS_LABELS.get(status, status),
                "value": display,
                "last_error": slot.get("last_error") or "",
            }
        )
    return panel


def _workflow_cards() -> list[dict]:
    """Built from the registry, not a hardcoded list.

    A workflow's supported languages are the keys of its `opening_messages`, so
    a workflow that adds a language appears here with it automatically, and
    registering a third workflow puts it on this page with no edit here.

    Both surfaces get a button rather than chat getting a link and voice getting
    a command to copy: `surface=voice` sends the same creation path to the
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
                        # Form fields rather than a query string: creation is a
                        # POST now, so the page renders a button per pair and
                        # the template adds `surface` for the voice one.
                        "fields": {**base, "language": code},
                    }
                    for code in workflow.opening_messages
                ],
            }
        )
    return cards


def home(request):
    """The only URL a reviewer needs to be given.

    Every entry point is reachable from here: both workflows, both languages,
    chat and voice, and the admin. Deliberately read-only — visiting `/` must
    never create a conversation as a side effect."""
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


@require_POST
def new_conversation(request):
    """POST /chat/new/ with workflow, employee_name and <seed context> as form
    fields — seeds a conversation and redirects to it.

    A POST because this writes. As a GET it ran on anything that touched the
    URL: a browser refresh, a link prefetch, a crawler, an editor previewing a
    pasted link — each one a conversation nobody started. POST -> redirect ->
    GET leaves the reader on the conversation, so a refresh re-reads that
    instead of seeding another.

    This does not make creation *idempotent*: a double-clicked button still
    starts two conversations, because there is nothing here to deduplicate on.
    A turn has one — see chat.models.TurnClaim — but a new conversation would
    need a stable reference from whatever asked for the outreach.

    This models the proactive-outreach flow: HR already knows who it's talking
    to, and knows whatever the system of record already holds, so all of it is
    seed context rather than something to ask about. For employee_return that
    means `expected_return_date` (without it `return_status` can only ever
    resolve to 'scheduled' or 'unknown', never 'delayed', since there is
    nothing to compare a revised date against); for internal_mobility it means
    the employee's current location and the one being opened.

    `language` selects the conversation language — send `language=es`."""
    workflow_name = request.POST.get("workflow", DEFAULT_WORKFLOW_NAME)
    employee_name = request.POST.get("employee_name", "Alex")
    workflow = registry.get(workflow_name)

    engine = TurnEngine(llm=get_llm_provider())
    store = DjangoPersistenceStore()

    context = {"employee_name": employee_name}
    for param in SEED_CONTEXT_PARAMS:
        value = request.POST.get(param)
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
    route = "chat:voice" if request.POST.get("surface") == "voice" else "chat:conversation"
    return redirect(route, conversation_id=outcome.new_state.conversation_id)


def transcript_json(request, conversation_id):
    """The voice UI's window into the conversation. It polls this rather than
    reading the audio pipeline: every turn is persisted before the agent
    finishes speaking it, so Postgres is a complete and current view of a live
    call — and the same view of a chat session."""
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
            "slots": _slot_states(row),
            "structured_output": row.structured_output or None,
        }
    )


def voice_call(request, conversation_id):
    """The voice UI. Serves the page; the call itself is WebRTC to
    `/api/offer` (`voice/server.py`)."""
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
        "slot_panel": _slot_states(row),
        "form": TurnForm(initial={"turn_index": row.turn_index}),
        "structured_output_json": (
            json.dumps(row.structured_output, indent=2) if row.structured_output else None
        ),
    }


def conversation_detail(request, conversation_id):
    """GET renders the conversation; POST advances it by one turn.

    Two response shapes, one code path. HTMX posts the same form to the same
    URL and gets back just the conversation fragment, which it swaps in place.
    Without the `HX-Request` header (JavaScript off, or curl) the view falls
    back to POST -> redirect -> GET and the page still works — and the
    fragment is the same template the full page includes, so the two render
    paths cannot drift.

    The engine and store are async (they have to be, for the voice pipeline);
    these views stay sync and bridge with async_to_sync."""
    store = DjangoPersistenceStore()
    row = get_object_or_404(Conversation, id=conversation_id)

    if request.method == "POST":
        form = TurnForm(request.POST)
        submitted_turn_matches = form.is_valid() and form.cleaned_data["turn_index"] == row.turn_index
        # The claim is the last guard and the only atomic one. The two before it
        # are check-then-act against a row read before the turn ran, and the
        # window between the check and the write is the entire ~4s the turn
        # spends in the model — long enough for a double-click to clear both.
        # `and` short-circuits, so a stale or completed submission never
        # consumes a claim.
        if (
            not row.is_complete
            and submitted_turn_matches
            and TurnClaim.claim(row.id, row.turn_index)
        ):
            runner = ConversationRunner(
                store=store,
                llm=get_llm_provider(),
                knowledge=PgVectorKnowledgeBase(),
            )
            try:
                # Note: Currently, the template uses only the DB row. 
                # For consistency and clarity, consider passing in the outcome as well, 
                # so the UI always reflects the latest LLM response and events.
                async_to_sync(runner.advance)(conversation_id, form.cleaned_data["message"])
            except ConcurrentModificationError:
                # Still reachable with the claim in place: it only covers
                # submissions that come through here, and the voice pipeline
                # writes to the same conversation without one. The store is the
                # real arbiter — losing that race is not an error, it just means
                # someone else already advanced this conversation. Fall through
                # and re-render whatever the winner produced, and *keep* the
                # claim: this turn ran, it simply lost.
                #
                # Must stay above the handler below. Reversed, a lost race would
                # release the claim and re-raise, turning a correct silent
                # fall-through into a 500.
                pass
            except Exception:
                # Give the claim back rather than making the client wait out the
                # lease before retrying. Safe wherever the turn failed, not just
                # before the write: either nothing was written and the index the
                # client holds is still the live one, or the write landed and a
                # resubmission of that index is rejected by the guard above
                # before the claim is ever consulted. `append_final_synthesis`
                # runs after `save_turn` commits, so that second case is real.
                TurnClaim.release(row.id, row.turn_index)
                raise
        # Stale/duplicate submissions (turn_index mismatch, already complete,
        # already claimed)
        # fall straight through and just re-render current state — no error, no
        # double-processing.
        if request.headers.get("HX-Request"):
            row.refresh_from_db()
            return render(request, "chat/_conversation.html", _render_context(store, row))
        return redirect("chat:conversation", conversation_id=conversation_id)

    row.refresh_from_db()
    return render(request, "chat/conversation.html", _render_context(store, row))
