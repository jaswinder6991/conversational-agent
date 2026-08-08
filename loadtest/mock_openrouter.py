"""A stand-in for OpenRouter that speaks the same wire protocol.

Point `OPENROUTER_BASE_URL` at this and the whole application stack stays real:
the same `AsyncOpenAI` client, the same httpx connection pool, the same SSE
stream parsing, the same forced-tool-call JSON path, the same timeouts. Only
the host changes. A fake `LLMProvider` would have replaced all of that with a
dict lookup, which is precisely the layer a load test needs to keep.

Two things it does deliberately:

**It holds the connection open for a configurable time.** The point of the
exercise is what the *application* does while it waits on a model, so the wait
has to be real. Defaults match the profile measured against the real models
(see `engine/turn.py`): the reply's first token at ~1s, extraction at ~4s.

**It drives conversations to completion.** It reads the open slots straight out
of the extraction system prompt — the engine renders them as `- slot_name: ...`
under "Still outstanding" — and answers the first one with a value known to
pass that slot's validator. So it is stateless, needs no session tracking, and
a conversation converges no matter how many turns it takes or which branches
open along the way. That matters because completion is what triggers
finalization, and finalization is the `save_turn` -> `append_final_synthesis`
double write, which is the most concurrency-sensitive path there is.

Extraction quality is explicitly *not* modelled — every turn fills exactly one
slot regardless of what the user said. This is a load test, not an eval.

    python -m uvicorn loadtest.mock_openrouter:app --port 8100

Tunables, all seconds: MOCK_REPLY_DELAY, MOCK_EXTRACTION_DELAY,
MOCK_EMBEDDING_DELAY. MOCK_FAILURE_RATE (0.0-1.0) returns 429s instead, for
testing how the app degrades under throttling.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
import uuid

REPLY_DELAY = float(os.environ.get("MOCK_REPLY_DELAY", "1.0"))
EXTRACTION_DELAY = float(os.environ.get("MOCK_EXTRACTION_DELAY", "4.0"))
EMBEDDING_DELAY = float(os.environ.get("MOCK_EMBEDDING_DELAY", "0.15"))
FAILURE_RATE = float(os.environ.get("MOCK_FAILURE_RATE", "0.0"))

# knowledge_pgvector.models.EMBEDDING_DIMENSIONS. A wrong width here would make
# pgvector reject the query, `PgVectorKnowledgeBase.search` would swallow it
# broadly, and the knowledge base's DB query — one of the connection sites this
# test exists to measure — would silently never run.
EMBEDDING_DIMENSIONS = 1536

# Values chosen to pass each slot's validator in workflows/employee_return.
# `return_date` is deliberately later than the seeded expected_return_date, so
# the `return_delay_reason` branch opens; `accommodation_needed` and
# `manager_callback_requested` are true for the same reason. A conversation
# therefore walks all ten slots rather than the seven-slot happy path, and the
# readback on callback_number adds its confirmation turn.
SLOT_ANSWERS: dict[str, object] = {
    "availability_confirmed": True,
    "return_date": "2026-09-15",
    "return_delay_reason": "still waiting on a physio referral",
    "medical_clearance": True,
    "accommodation_needed": True,
    "accommodation_details": "avoid prolonged standing for the first few weeks",
    "weekly_hours": 20,
    "shift_preference": "morning",
    "manager_callback_requested": True,
    "callback_number": "+34600123456",
}

_OUTSTANDING_HEADER = "Still outstanding"
_BULLET = re.compile(r"^- ([a-z_]+):")

# Long enough to be a realistic number of tokens to stream, short enough that
# the mock is never the bottleneck.
_REPLY_TEXT = (
    "Thanks for letting me know — that's noted. "
    "Just one more thing before I let you go: could you tell me a little about that?"
)


def _open_slots(system_prompt: str) -> list[str]:
    """Slot names from the extraction prompt's "Still outstanding" block.

    Stops at the first line that is neither a bullet nor a bullet's indented
    continuation, because the sections that follow (candidate slots, already-
    recorded slots) use the same bullet shape and must not be read as open.
    """
    _, _, tail = system_prompt.partition(_OUTSTANDING_HEADER)
    if not tail:
        return []
    names = []
    for line in tail.splitlines()[1:]:
        match = _BULLET.match(line)
        if match:
            names.append(match.group(1))
        elif line.startswith("  ") or not line.strip():
            continue
        else:
            break
    return names


def _extraction_arguments(messages: list[dict]) -> str:
    system = next((m["content"] for m in messages if m.get("role") == "system"), "")
    for name in _open_slots(system):
        if name in SLOT_ANSWERS:
            return json.dumps(
                {
                    "slot_extractions": [
                        {
                            "slot_name": name,
                            "value": SLOT_ANSWERS[name],
                            "resolution": "answered",
                        }
                    ]
                }
            )
    # Nothing recognised: report an empty extraction rather than inventing a
    # slot. The turn still completes, it just records nothing.
    return json.dumps({"slot_extractions": []})


def _tool_call_body(model: str, tool_name: str, messages: list[dict]) -> dict:
    if tool_name == "submit_final_synthesis":
        arguments = json.dumps(
            {
                "conversation_summary": (
                    "Employee confirmed a delayed return, has medical clearance, "
                    "needs a standing accommodation and asked for a manager callback."
                ),
                "sentiment": "neutral",
            }
        )
    else:
        arguments = _extraction_arguments(messages)

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{uuid.uuid4().hex[:16]}",
                            "type": "function",
                            "function": {"name": tool_name, "arguments": arguments},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


async def _read_body(receive) -> bytes:
    body = b""
    while True:
        message = await receive()
        body += message.get("body", b"")
        if not message.get("more_body"):
            return body


async def _send_json(send, payload: dict, status: int = 200) -> None:
    raw = json.dumps(payload).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(raw)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": raw})


async def _stream_reply(send, model: str) -> None:
    """SSE in OpenAI's chunk format, which is what the SDK's stream parser
    expects. The delay lands before the first chunk — that is what the reply
    call's time-to-first-token means, and it is the window the application
    spends holding whatever it is holding."""
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"text/event-stream"),
                (b"cache-control", b"no-cache"),
            ],
        }
    )
    await asyncio.sleep(REPLY_DELAY)

    words = _REPLY_TEXT.split(" ")
    for index, word in enumerate(words):
        chunk = {
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": word if index == 0 else f" {word}"},
                    "finish_reason": None,
                }
            ],
        }
        await send(
            {
                "type": "http.response.body",
                "body": f"data: {json.dumps(chunk)}\n\n".encode(),
                "more_body": True,
            }
        )

    final = {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    await send(
        {
            "type": "http.response.body",
            "body": f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode(),
            "more_body": True,
        }
    )
    await send({"type": "http.response.body", "body": b"", "more_body": False})


async def app(scope, receive, send) -> None:
    if scope["type"] != "http":
        return

    path = scope["path"]
    body = await _read_body(receive)

    if FAILURE_RATE and random.random() < FAILURE_RATE:
        await _send_json(
            send,
            {"error": {"message": "rate limited (mock)", "type": "rate_limit_error"}},
            status=429,
        )
        return

    if path.endswith("/embeddings"):
        await asyncio.sleep(EMBEDDING_DELAY)
        await _send_json(
            send,
            {
                "object": "list",
                "model": "mock-embedding",
                "data": [
                    {
                        "object": "embedding",
                        "index": 0,
                        # Constant vector: the point is to exercise the pgvector
                        # query and the DB connection it needs, not to retrieve
                        # anything meaningful.
                        "embedding": [0.01] * EMBEDDING_DIMENSIONS,
                    }
                ],
                "usage": {"prompt_tokens": 0, "total_tokens": 0},
            },
        )
        return

    if path.endswith("/chat/completions"):
        payload = json.loads(body or b"{}")
        model = payload.get("model", "mock-model")

        if payload.get("tools"):
            await asyncio.sleep(EXTRACTION_DELAY)
            tool_name = (
                payload.get("tool_choice", {}).get("function", {}).get("name")
                or payload["tools"][0]["function"]["name"]
            )
            await _send_json(send, _tool_call_body(model, tool_name, payload["messages"]))
            return

        if payload.get("stream"):
            await _stream_reply(send, model)
            return

        await asyncio.sleep(REPLY_DELAY)
        await _send_json(
            send,
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": _REPLY_TEXT},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
        return

    await _send_json(send, {"error": {"message": f"unmocked path {path}"}}, status=404)
