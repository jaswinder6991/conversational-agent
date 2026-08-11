"""The landing page is the first thing a reviewer opens, so the things that
would embarrass it are worth asserting: a dead demo link, a workflow missing
from the page, or a page that creates data just by being viewed.
"""

from __future__ import annotations

import html
import re

import pytest
from django.test import Client
from django.urls import reverse

from engine.registry import registry
from persistence_django.models import Conversation

pytestmark = pytest.mark.django_db

_ENTRY_FORM = re.compile(r'<form class="entry"[^>]*action="/chat/new/".*?</form>', re.S)
_HIDDEN_FIELD = re.compile(r'name="([^"]+)" value="([^"]*)"')


def _conversation_id(location: str) -> str:
    """The two surfaces redirect to different shapes — `/chat/<id>/` and
    `/chat/<id>/voice/` — so pull the UUID out rather than taking the last
    path segment."""
    return re.search(r"/chat/([0-9a-f-]{36})/", location).group(1)


def _demo_entries(client: Client) -> list[dict[str, str]]:
    """Every way in the landing page offers, as the form data a browser would
    post. They are forms rather than links because creation writes — as a GET,
    a refresh or a link prefetch started a conversation."""
    body = client.get("/").content.decode()
    return [
        {name: html.unescape(value) for name, value in _HIDDEN_FIELD.findall(form)}
        for form in _ENTRY_FORM.findall(body)
    ]


def _start(client: Client, entry: dict[str, str]):
    return client.post(reverse("chat:new_conversation"), entry)


def test_every_registered_workflow_appears(client):
    """Built from the registry, so a third workflow needs no edit to the page."""
    body = client.get("/").content.decode()
    assert client.get("/").status_code == 200
    for name in registry.names():
        assert name in body


def test_every_workflow_language_pair_has_an_entry_on_both_surfaces(client):
    """A workflow's supported languages are the keys of its opening_messages,
    and each one is offered as chat *and* as voice — voice is a button now, not
    a command to copy into another terminal."""
    pairs = sum(len(registry.get(name).opening_messages) for name in registry.names())
    entries = _demo_entries(client)

    assert len(entries) == pairs * 2
    assert len([entry for entry in entries if entry.get("surface") == "voice"]) == pairs


def test_every_demo_entry_actually_starts_a_conversation(client):
    """The failure this exists for: `internal_mobility_v1`'s opening message
    interpolates `city` and `current_site`, so an entry that omits
    them raises KeyError before the conversation exists. A reviewer clicking a
    button on the front page and getting a 500 is the worst first impression
    available, and nothing else in the suite covers these."""
    entries = _demo_entries(client)
    assert entries, "the landing page offered no way in"

    for entry in entries:
        response = _start(client, entry)
        assert response.status_code == 302, f"{entry} did not start a conversation"

        row = Conversation.objects.get(id=_conversation_id(response["Location"]))
        greeting = row.messages.first()
        assert greeting.role == "agent"
        # A KeyError would have raised, but an unsubstituted placeholder would
        # not — it would just render "{current_site}" at the employee.
        assert "{" not in greeting.content


def test_the_landing_page_creates_nothing(client):
    """`/` used to redirect to `/chat/new/`, so opening the root URL wrote a
    conversation to the database. It is an index now."""
    before = Conversation.objects.count()
    assert client.get("/").status_code == 200
    assert Conversation.objects.count() == before


def test_starting_a_conversation_requires_a_post(client):
    """The point of the change: a GET to this URL wrote a conversation, so a
    refresh, a link prefetch or a crawler started one. It must not be reachable
    that way at all — a redirect would just move the problem."""
    entry = _demo_entries(client)[0]
    before = Conversation.objects.count()

    response = client.get(reverse("chat:new_conversation"), entry)

    assert response.status_code == 405
    assert Conversation.objects.count() == before


def test_recent_conversations_are_listed_newest_first(client):
    started = [
        Conversation.objects.get(id=_conversation_id(_start(client, entry)["Location"]))
        for entry in _demo_entries(client)
    ]
    body = client.get("/").content.decode()

    missing = [row.id for row in started if str(row.id) not in body]
    assert not missing, f"recent conversations missing from the page: {missing}"

    # `started` is in creation order, so its positions on the page must be the
    # exact reverse. This is what the `-created_at` index on Conversation is
    # for, and the only ordering assertion that would catch it silently
    # flipping.
    positions = [body.index(str(row.id)) for row in started]
    assert positions == sorted(positions, reverse=True), (
        f"recent conversations are not newest-first: {positions}"
    )


def test_voice_entries_land_on_the_voice_ui(client):
    """One creation path, two destinations. A voice call needs the conversation
    to exist before it can be dialled — the greeting must be written down for
    the bot to speak it — so `surface=voice` redirects to the call page rather
    than voice creating its own conversation."""
    voice_entries = [entry for entry in _demo_entries(client) if entry.get("surface") == "voice"]
    assert voice_entries

    for entry in voice_entries:
        response = _start(client, entry)
        assert response.status_code == 302
        assert response["Location"].endswith("/voice/"), response["Location"]
        assert client.get(response["Location"]).status_code == 200


def test_the_transcript_endpoint_reports_what_the_voice_ui_needs(client):
    """The voice UI polls this instead of tapping the audio pipeline: every turn
    is persisted before the agent finishes speaking it, so the database is a
    current view of a live call."""
    entry = next(entry for entry in _demo_entries(client) if "surface" not in entry)
    conversation_id = _conversation_id(_start(client, entry)["Location"])

    payload = client.get(f"/chat/{conversation_id}/transcript.json").json()

    assert payload["turn_index"] == 0
    assert payload["is_complete"] is False
    assert payload["language"] in {"en", "es"}
    assert payload["structured_output"] is None
    # The greeting is already there, so the panel has something to show before
    # the microphone permission prompt is even answered.
    assert [message["role"] for message in payload["messages"]] == ["agent"]
    assert payload["messages"][0]["content"]


def test_the_transcript_endpoint_reports_the_conversation_language(client):
    """The call UI shows the current language, and it has to come from stored
    state rather than from whatever the call was dialled with — the whole point
    is that it can change mid-conversation."""
    spanish = next(
        entry
        for entry in _demo_entries(client)
        if entry.get("language") == "es" and "surface" not in entry
    )
    conversation_id = _conversation_id(_start(client, spanish)["Location"])

    assert client.get(f"/chat/{conversation_id}/transcript.json").json()["language"] == "es"
