"""Locust user that drives a whole text conversation, turn by turn, to completion.

    source loadtest/env.sh
    locust -f loadtest/locustfile.py --host http://127.0.0.1:8000

Two things this asserts that a naive HTTP load test would not, both because a
200 from `chat/views.py` does not mean the turn landed:

* **The turn advanced.** A `turn_index` mismatch and a lost
  `ConcurrentModificationError` race both fall through to a normal re-render
  ([chat/views.py](../chat/views.py)). Each user drives its own conversation, so
  the index should advance by exactly one every time; anything else is real
  signal.
* **The model was actually reached.** An `LLMFailure` does not raise — the
  engine returns a canned apology and *still advances the turn counter*
  (`TurnEngine.failed_turn`). Under throttling that would otherwise read as a
  clean run with excellent latency, so the apology is matched and counted as a
  failure.

Zero think time and a synchronised start, because the question is what happens
with N conversations genuinely in flight at once. With think time, 100 users is
nowhere near 100 concurrent turns and the ceiling never appears.
"""

from __future__ import annotations

import itertools
import re
import time

from locust import HttpUser, constant, events, task

# Nothing here depends on the content: the mock fills whichever slot is open
# next regardless of what the user said. The question mark matters though —
# `knowledge_pgvector.gate.looks_like_a_question` short-circuits retrieval for
# anything that isn't a question, and retrieval is one of the DB connection
# sites under measurement, so at least one turn has to trip that gate.
UTTERANCES = [
    "Yes, I should be able to come back as planned.",
    "What does the policy say about returning on reduced hours?",
    "The 15th of September, I'm running a bit late.",
    "Still waiting on a physio referral, unfortunately.",
    "Yes, my doctor signed me off last week.",
    "I'll need to avoid standing for long periods.",
    "About twenty hours a week to start with.",
    "Mornings would be best for me.",
    "Yes, I'd like my manager to give me a call.",
    "It's plus three four six zero zero one two three four five six.",
    "Yes, that's right.",
]

# A conversation walks ten slots plus a readback confirmation. This is a
# runaway guard, not an expected length — if it trips, the conversation is not
# converging and that is itself the finding.
MAX_TURNS = 25

FAILURE_REPLY = "Sorry, I had trouble with that"

_CSRF = re.compile(r'name="csrfmiddlewaretoken" value="([^"]+)"')
_TURN = re.compile(r'name="turn_index"[^>]*value="([^"]*)"')

_conversation_counter = itertools.count()


def _field(pattern: re.Pattern[str], html: str) -> str | None:
    match = pattern.search(html)
    return match.group(1) if match else None


class ChatConversationUser(HttpUser):
    """One user == one conversation at a time, driven to completion, then a new
    one. Keeps N conversations continuously in flight for N users."""

    wait_time = constant(0)

    @task
    def run_conversation(self) -> None:
        started = time.monotonic()
        conversation_url = self._create_conversation()
        if conversation_url is None:
            return

        html = self._open_conversation(conversation_url)
        if html is None:
            return

        turns = 0
        while turns < MAX_TURNS:
            turn_index = _field(_TURN, html)
            if turn_index is None:
                # No form in the fragment means the conversation is complete —
                # which also means finalization ran, so the save_turn ->
                # append_final_synthesis double write is covered.
                self._fire(
                    "conversation complete",
                    started,
                    response_length=turns,
                )
                return

            html = self._post_turn(conversation_url, html, turn_index, turns)
            if html is None:
                return
            turns += 1

        self._fire(
            "conversation complete",
            started,
            exception=RuntimeError(f"did not complete within {MAX_TURNS} turns"),
        )

    # -- steps ---------------------------------------------------------------

    def _create_conversation(self) -> str | None:
        """`/chat/new/` seeds a conversation and redirects to it. No LLM call
        happens here — `TurnEngine.start` just formats the workflow's canned
        greeting — so this is a pure DB write."""
        params = {
            "workflow": "employee_return_v1",
            "employee_name": f"Loadtest{next(_conversation_counter)}",
            "expected_return_date": "2026-09-01",
        }
        with self.client.get(
            "/chat/new/",
            params=params,
            allow_redirects=False,
            name="GET /chat/new/",
            catch_response=True,
        ) as response:
            location = response.headers.get("Location")
            if response.status_code not in (301, 302) or not location:
                response.failure(f"expected a redirect, got {response.status_code}")
                return None
            response.success()
            return location

    def _open_conversation(self, url: str) -> str | None:
        with self.client.get(url, name="GET /chat/[id]/", catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"status {response.status_code}")
                return None
            response.success()
            return response.text

    def _post_turn(self, url: str, html: str, turn_index: str, turn: int) -> str | None:
        csrf = _field(_CSRF, html)
        if csrf is None:
            return None

        payload = {
            "csrfmiddlewaretoken": csrf,
            "turn_index": turn_index,
            "message": UTTERANCES[turn % len(UTTERANCES)],
        }
        headers = {"HX-Request": "true", "Referer": self.host + url}

        with self.client.post(
            url,
            data=payload,
            headers=headers,
            name=f"POST turn[{turn:02d}]",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"status {response.status_code}")
                return None

            body = response.text
            if FAILURE_REPLY in body:
                # 200, turn counter advanced, no exception — and the model was
                # never successfully reached. See the module docstring.
                response.failure("LLM failure: agent returned the canned apology")
                return body

            next_index = _field(_TURN, body)
            if next_index is not None and next_index != str(int(turn_index) + 1):
                response.failure(
                    f"turn did not advance: submitted {turn_index}, got back {next_index}"
                )
                return body

            response.success()
            return body

    # -- reporting -----------------------------------------------------------

    def _fire(self, name: str, started: float, response_length: int = 0, exception=None) -> None:
        events.request.fire(
            request_type="CONV",
            name=name,
            response_time=(time.monotonic() - started) * 1000,
            response_length=response_length,
            exception=exception,
            context={},
        )
