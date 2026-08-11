"""The claim is what stops a double-submitted turn from paying for itself twice.

`save_turn`'s turn_index guard already stops it from being *applied* twice, and
tests/persistence_django/test_concurrency.py covers that. What it cannot do is
stop the duplicate from running: it is consulted after the turn's model calls,
so by the time it rejects anything the tokens are spent. These tests are about
the rejection happening first.

Note what is deliberately not tested here: the existing stale-index tests post a
turn_index the row has moved past, so they are rejected by `submitted_turn_matches`
before a claim is ever reached — they pass whether or not this works. The claim
has to be exercised as the sole rejecter, which means claiming it up front (the
sync test client cannot post two requests at once) or calling it directly.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from django.test import Client
from django.urls import reverse
from django.utils import timezone

from chat.models import CLAIM_LEASE, TurnClaim
from persistence_django.models import Conversation

pytestmark = pytest.mark.django_db


def _start(client: Client) -> Conversation:
    response = client.post(reverse("chat:new_conversation"), {"employee_name": "David"})
    return Conversation.objects.get(id=response["Location"].rstrip("/").split("/")[-1])


def test_the_same_turn_can_only_be_claimed_once(client):
    row = _start(client)

    assert TurnClaim.claim(row.id, row.turn_index) is True
    assert TurnClaim.claim(row.id, row.turn_index) is False


def test_each_turn_index_is_claimed_independently(client):
    """The guard is per-turn, not per-conversation: a conversation that has
    advanced must still be able to take its next turn."""
    row = _start(client)

    assert TurnClaim.claim(row.id, row.turn_index) is True
    assert TurnClaim.claim(row.id, row.turn_index + 1) is True


def test_an_expired_claim_can_be_taken_over(client):
    """A process that dies mid-turn leaves its claim behind. Without the lease
    that conversation would be wedged at that turn forever — the client keeps
    resubmitting the same live index and keeps being refused."""
    row = _start(client)
    assert TurnClaim.claim(row.id, row.turn_index) is True

    TurnClaim.objects.filter(conversation_id=row.id, turn_index=row.turn_index).update(
        claimed_at=timezone.now() - CLAIM_LEASE - timedelta(seconds=1)
    )

    assert TurnClaim.claim(row.id, row.turn_index) is True
    # And taking it over resets the lease, so the next duplicate is refused
    # again rather than every submission getting through from then on.
    assert TurnClaim.claim(row.id, row.turn_index) is False


def test_a_claim_still_inside_its_lease_is_not_taken_over(client):
    row = _start(client)
    assert TurnClaim.claim(row.id, row.turn_index) is True

    TurnClaim.objects.filter(conversation_id=row.id, turn_index=row.turn_index).update(
        claimed_at=timezone.now() - CLAIM_LEASE + timedelta(seconds=30)
    )

    assert TurnClaim.claim(row.id, row.turn_index) is False


def test_releasing_a_claim_allows_an_immediate_retry(client):
    """A turn that failed outright wrote nothing, so the index the client holds
    is still live and resubmitting it must work — without waiting out the
    lease."""
    row = _start(client)
    assert TurnClaim.claim(row.id, row.turn_index) is True

    TurnClaim.release(row.id, row.turn_index)

    assert TurnClaim.claim(row.id, row.turn_index) is True


def test_an_already_claimed_turn_is_not_run(client):
    """The view wiring, not just the helper. Claiming up front stands in for a
    first request that is still in flight — the sync test client cannot post two
    at once — and the second submission must be refused with a valid, current
    turn_index, which is precisely what the older guards let through."""
    row = _start(client)
    assert TurnClaim.claim(row.id, row.turn_index) is True

    response = client.post(
        reverse("chat:conversation", args=[row.id]),
        {"message": "yes", "turn_index": row.turn_index},
    )

    assert response.status_code == 302
    row.refresh_from_db()
    assert row.turn_index == 0, "a claimed turn ran anyway"
    assert row.messages.filter(role="user").count() == 0


def test_a_normal_turn_leaves_its_claim_behind(client):
    """Claims are kept rather than deleted on success: deleting one would reopen
    the window for a duplicate arriving after the turn committed."""
    row = _start(client)

    client.post(
        reverse("chat:conversation", args=[row.id]),
        {"message": "yes", "turn_index": row.turn_index},
    )

    row.refresh_from_db()
    assert row.turn_index == 1
    assert TurnClaim.objects.filter(conversation_id=row.id, turn_index=0).exists()


def test_claims_are_removed_with_their_conversation(client):
    """One row per turn is the same order of growth as the messages a turn
    writes, and it is bounded the same way — by the conversation's lifetime."""
    row = _start(client)
    assert TurnClaim.claim(row.id, row.turn_index) is True

    Conversation.objects.filter(id=row.id).delete()

    assert TurnClaim.objects.filter(conversation_id=row.id).count() == 0
