"""The landing page is the first thing a reviewer opens, so the things that
would embarrass it are worth asserting: a dead demo link, a workflow missing
from the page, or a page that creates data just by being viewed.
"""

from __future__ import annotations

import re

import pytest
from django.test import Client
from django.urls import reverse

from engine.registry import registry
from persistence_django.models import Conversation

pytestmark = pytest.mark.django_db


def _conversation_id(location: str) -> str:
    """The two surfaces redirect to different shapes — `/chat/<id>/` and
    `/chat/<id>/voice/` — so pull the UUID out rather than taking the last
    path segment."""
    return re.search(r"/chat/([0-9a-f-]{36})/", location).group(1)


def _demo_links(client: Client) -> list[str]:
    body = client.get("/").content.decode()
    return [link.replace("&amp;", "&") for link in re.findall(r'href="(/chat/new/\?[^"]+)"', body)]


def test_every_registered_workflow_appears(client):
    """Built from the registry, so a third workflow needs no edit to the page."""
    body = client.get("/").content.decode()
    assert client.get("/").status_code == 200
    for name in registry.names():
        assert name in body


def test_every_workflow_language_pair_has_a_link_on_both_surfaces(client):
    """A workflow's supported languages are the keys of its opening_messages,
    and each one is offered as chat *and* as voice — voice is a link now, not a
    command to copy into another terminal."""
    pairs = sum(len(registry.get(name).opening_messages) for name in registry.names())
    links = _demo_links(client)

    assert len(links) == pairs * 2
    assert len([link for link in links if "surface=voice" in link]) == pairs


def test_every_demo_link_actually_starts_a_conversation(client):
    """The failure this exists for: `internal_mobility_v1`'s opening message
    interpolates `current_location` and `new_location`, so a link that omits
    them raises KeyError before the conversation exists. A reviewer clicking a
    button on the front page and getting a 500 is the worst first impression
    available, and nothing else in the suite covers these URLs."""
    links = _demo_links(client)
    assert links, "the landing page offered no way in"

    for link in links:
        response = client.get(link)
        assert response.status_code == 302, f"{link} did not start a conversation"

        row = Conversation.objects.get(id=_conversation_id(response["Location"]))
        greeting = row.messages.first()
        assert greeting.role == "agent"
        # A KeyError would have raised, but an unsubstituted placeholder would
        # not — it would just render "{new_location}" at the employee.
        assert "{" not in greeting.content


def test_the_landing_page_creates_nothing(client):
    """`/` used to redirect to `/chat/new/`, so opening the root URL wrote a
    conversation to the database. It is an index now."""
    before = Conversation.objects.count()
    assert client.get("/").status_code == 200
    assert Conversation.objects.count() == before


def test_recent_conversations_are_listed_newest_first(client):
    started = [
        Conversation.objects.get(id=_conversation_id(client.get(link)["Location"]))
        for link in _demo_links(client)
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


def test_voice_links_land_on_the_voice_ui(client):
    """One creation path, two destinations. A voice call needs the conversation
    to exist before it can be dialled — the greeting must be written down for
    the bot to speak it — so `?surface=voice` redirects to the call page rather
    than voice creating its own conversation."""
    voice_links = [link for link in _demo_links(client) if "surface=voice" in link]
    assert voice_links

    for link in voice_links:
        response = client.get(link)
        assert response.status_code == 302
        assert response["Location"].endswith("/voice/"), response["Location"]
        assert client.get(response["Location"]).status_code == 200


def test_the_transcript_endpoint_reports_what_the_voice_ui_needs(client):
    """The voice UI polls this instead of tapping the audio pipeline: every turn
    is persisted before the agent finishes speaking it, so the database is a
    current view of a live call."""
    link = next(link for link in _demo_links(client) if "surface=voice" not in link)
    conversation_id = _conversation_id(client.get(link)["Location"])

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
        link for link in _demo_links(client) if "language=es" in link and "surface=voice" not in link
    )
    conversation_id = _conversation_id(client.get(spanish)["Location"])

    assert client.get(f"/chat/{conversation_id}/transcript.json").json()["language"] == "es"
