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


def _demo_links(client: Client) -> list[str]:
    body = client.get("/").content.decode()
    return [link.replace("&amp;", "&") for link in re.findall(r'href="(/chat/new/\?[^"]+)"', body)]


def test_every_registered_workflow_appears(client):
    """Built from the registry, so a third workflow needs no edit to the page."""
    body = client.get("/").content.decode()
    assert client.get("/").status_code == 200
    for name in registry.names():
        assert name in body


def test_every_workflow_language_pair_has_a_link(client):
    """A workflow's supported languages are the keys of its opening_messages."""
    expected = sum(len(registry.get(name).opening_messages) for name in registry.names())
    assert len(_demo_links(client)) == expected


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

        row = Conversation.objects.get(id=response["Location"].rstrip("/").split("/")[-1])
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
        Conversation.objects.get(id=client.get(link)["Location"].rstrip("/").split("/")[-1])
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
