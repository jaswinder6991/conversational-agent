from __future__ import annotations

import re
from datetime import date, timedelta

import pytest
from django.test import Client
from django.urls import reverse

from persistence_django.models import Conversation

pytestmark = pytest.mark.django_db

# `return_date` is validated against a window around today, so these move with
# the clock rather than ageing into failures.
EXPECTED_RETURN = (date.today() + timedelta(days=21)).isoformat()
REVISED_RETURN = (date.today() + timedelta(days=35)).isoformat()

# One answer per open slot, in workflow declaration order. The conditional slots
# (return_delay_reason, accommodation_details, weekly_hours, callback_number)
# never open on this path, so they get no answer.
HAPPY_PATH = ["yes", EXPECTED_RETURN, "yes", "no", "morning", "no"]


def _start(client: Client, employee_name="David") -> Conversation:
    url = reverse("chat:new_conversation") + f"?employee_name={employee_name}"
    response = client.get(url)
    assert response.status_code == 302
    conversation_id = response["Location"].rstrip("/").split("/")[-1]
    return Conversation.objects.get(id=conversation_id)


def test_new_conversation_seeds_state_and_greeting(client):
    row = _start(client)
    assert row.workflow_name == "employee_return_v1"
    assert row.context["employee_name"] == "David"
    assert row.messages.count() == 1
    assert row.messages.first().role == "agent"


def test_expected_return_date_is_reachable_and_produces_delayed_status(client):
    """Regression: return_status can only ever resolve to 'delayed' if
    expected_return_date was actually seeded through a real entry point, not
    just injected by a test fixture — this drives it through the same GET
    query param a reviewer or the seed command would use."""
    url = (
        reverse("chat:new_conversation")
        + f"?employee_name=David&expected_return_date={EXPECTED_RETURN}"
    )
    response = client.get(url)
    conversation_id = response["Location"].rstrip("/").split("/")[-1]
    row = Conversation.objects.get(id=conversation_id)
    assert row.context["expected_return_date"] == EXPECTED_RETURN

    conv_url = reverse("chat:conversation", args=[row.id])
    # The revised, later date opens return_delay_reason, so a delayed return
    # costs one extra answer: the reason.
    for answer in ["yes", REVISED_RETURN, "physio pushed it back", "yes", "no", "morning", "no"]:
        row.refresh_from_db()
        client.post(conv_url, {"message": answer, "turn_index": row.turn_index})

    row.refresh_from_db()
    assert row.is_complete is True
    assert row.structured_output["return_status"] == "delayed"
    assert row.structured_output["return_delay_reason"] == "physio pushed it back"


def test_get_conversation_renders_transcript_and_form(client):
    row = _start(client)
    response = client.get(reverse("chat:conversation", args=[row.id]))
    assert response.status_code == 200
    assert b"Employee Return Coordinator" in response.content


def test_full_conversation_completes_and_produces_structured_output(client):
    row = _start(client, employee_name="David")
    url = reverse("chat:conversation", args=[row.id])

    # The injected fake answers one open slot per turn, in workflow declaration
    # order.
    for answer in HAPPY_PATH:
        row.refresh_from_db()
        response = client.post(url, {"message": answer, "turn_index": row.turn_index})
        assert response.status_code == 302

    row.refresh_from_db()
    assert row.is_complete is True
    assert row.structured_output is not None
    assert row.structured_output["employee_name"] == "David"
    assert row.structured_output["return_status"] == "scheduled"
    assert row.structured_output["manager_follow_up"] is False


def test_stale_turn_index_submission_is_ignored_not_double_applied(client):
    row = _start(client)
    url = reverse("chat:conversation", args=[row.id])

    client.post(url, {"message": "yes", "turn_index": row.turn_index})
    row.refresh_from_db()
    advanced_turn_index = row.turn_index
    assert advanced_turn_index >= 1

    # Resubmit the OLD turn_index (simulating a double-click / replay) — must
    # be a no-op, not applied a second time.
    response = client.post(url, {"message": "yes again", "turn_index": 0})
    assert response.status_code == 302
    row.refresh_from_db()
    assert row.turn_index == advanced_turn_index


def test_htmx_post_returns_the_fragment_not_a_redirect(client):
    row = _start(client)
    response = client.post(
        reverse("chat:conversation", args=[row.id]),
        {"message": "yes", "turn_index": row.turn_index},
        headers={"hx-request": "true"},
    )
    assert response.status_code == 200
    body = response.content
    assert b'id="conversation"' in body
    assert b"<html" not in body  # a fragment, not the whole page
    # Django's {# #} comment syntax is single-line only; a multi-line one is
    # rendered to the page as visible text rather than stripped. Caught in a
    # browser, cheap to keep caught here.
    assert b"{#" not in body and b"{%" not in body


def test_consecutive_htmx_turns_keep_advancing(client):
    """Regression guard for the failure the HTMX path makes possible: the
    fragment must carry the *post-advance* turn_index. If it echoed the index
    the request came in with, the next submission would hit the stale-index
    guard and be silently discarded — the conversation would look alive and
    accept nothing."""
    row = _start(client)
    url = reverse("chat:conversation", args=[row.id])
    headers = {"hx-request": "true"}

    # Never re-read turn_index from the DB — read it back out of the rendered
    # fragment, exactly as the browser would.
    turn_index = row.turn_index
    for answer in HAPPY_PATH[:3]:
        response = client.post(url, {"message": answer, "turn_index": turn_index}, headers=headers)
        assert response.status_code == 200
        match = re.search(rb'name="turn_index"[^>]*value="(\d+)"', response.content)
        assert match, "fragment must render a turn_index for the next submission"
        next_index = int(match.group(1))
        assert next_index > turn_index, "fragment carried a stale turn_index"
        turn_index = next_index

    row.refresh_from_db()
    assert row.turn_index == turn_index
    assert row.messages.filter(role="user").count() == 3


def test_htmx_and_plain_post_render_the_same_conversation_markup(client):
    """The fragment is {% include %}d by the full page, so a turn taken over
    HTMX must produce the same conversation markup a reload would."""
    row = _start(client)
    url = reverse("chat:conversation", args=[row.id])

    fragment = client.post(
        url, {"message": "yes", "turn_index": row.turn_index}, headers={"hx-request": "true"}
    ).content.decode()
    full_page = client.get(url).content.decode()

    # Django masks the CSRF token with a fresh salt on every render, so it is
    # legitimately different between the two responses.
    def _strip_csrf(html: str) -> str:
        return re.sub(r'(name="csrfmiddlewaretoken" value=")[^"]*', r"\1", html)

    body = _strip_csrf(fragment[fragment.index('<div id="conversation">') :].strip())
    assert body in _strip_csrf(full_page)


def test_posting_to_a_completed_conversation_is_a_no_op(client):
    row = _start(client)
    url = reverse("chat:conversation", args=[row.id])
    for answer in HAPPY_PATH:
        row.refresh_from_db()
        client.post(url, {"message": answer, "turn_index": row.turn_index})

    row.refresh_from_db()
    assert row.is_complete is True
    message_count_before = row.messages.count()

    client.post(url, {"message": "hello?", "turn_index": row.turn_index})
    row.refresh_from_db()
    assert row.messages.count() == message_count_before
