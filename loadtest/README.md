# Load testing the chat path

Chat only — voice is one process per call and does not share this bottleneck.

## What this found

A chat turn spends about four seconds inside two OpenRouter calls and about ten
milliseconds inside Postgres. It held a database connection for all of it.

Django's ASGI handler wraps every request in a `ThreadSensitiveContext`, so each
in-flight request gets its own executor thread; `ConnectionHandler` is
thread-critical, so the connection is thread-local to that thread; and nothing
closes it until `request_finished`. One connection per in-flight request, held
across somebody else's network latency.

Measured at 100 concurrent conversations, Postgres reported **100 connections,
of which a mean of 0.1 were doing anything**. The ceiling was never how much
work the database could do. It was how many handles the application was holding
while it waited.

Closing the connection at the end of each database operation instead of at the
end of the request removes the hold. A psycopg pool then makes the extra opens
free. Both are off by default and enabled by environment variable, so a run is
a config flip rather than a code edit.

### The numbers

100 concurrent conversations, `max_connections=300` so every configuration runs
to completion and they are comparable on latency rather than on who errored
first:

| | unfixed | release only | release + pool(20) |
|---|---|---|---|
| peak Postgres connections | 100 | 35 | **20** |
| mean idle while loaded | 98.6 | **2.7** | 19.1 |
| longest connection hold | 8.07s | **0.18s** | 67.8s † |
| connection churn | 4,985 (19.3/s) | 14,221 (57.0/s) | **140 (0.5/s)** |
| connects per request | ~1.0 | **~3.6** | ~0.03 |
| requests / failures | 5,062 / 0 | 4,000 / 0 | 5,056 / 0 |
| turn latency p50 | 4,100ms | 4,100ms | 4,100ms |

† Not a request holding a connection — that is a pooled connection sitting warm
between uses, which is the pool working. Same reason the run ends with 20
connections still open rather than draining to zero: psycopg keeps pool members
and only shrinks toward `min_size` after `max_idle`. A plateau that *doesn't*
drain is only a leak when pooling is off.

The middle column is why the two flags belong together. Releasing alone fixes
the hold completely — mean idle drops from 98.6 connections to 2.7, and the
longest hold from eight seconds to under a fifth of one — but it pays for it in
handshakes, going from about one connect per request to about 3.6. The pool
makes those reopens free, and peak connections then follows
`DB_POOL_MAX_SIZE` rather than how many conversations are in flight.

Latency and throughput are unchanged throughout, which is the expected result:
the app was never *slow*, it was holding a scarce resource it was not using.

### The ceiling it removes

150 concurrent conversations, 90s, at Postgres's **stock `max_connections=100`**
— the configuration this repo ships:

| | unfixed | release + pool(20) |
|---|---|---|
| requests failed | **3,323 of 6,128 (54%)** | 0 of 3,583 |
| conversations completed | **10** | **150** |

Every failure was HTTP 500 from `FATAL: sorry, too many clients already`
(13,508 of them in the server log). Fifteen times more completed conversations
under identical conditions.

## Running it

```bash
source loadtest/env.sh                    # mock base URL, junk API key, flags
docker compose up -d db
.venv/bin/python -m uvicorn loadtest.mock_openrouter:app --port 8100 &
.venv/bin/python -m uvicorn config.asgi:application --port 8000 &   # no --reload

.venv/bin/python -m loadtest.sample loadtest/results/run.csv &      # 1 Hz sampler
.venv/bin/locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 \
    --headless -u 100 -r 100 -t 180s --processes 4 \
    --csv loadtest/results/run --html loadtest/results/run.html

.venv/bin/python -m loadtest.summarise loadtest/results/run
```

Drop `--headless` and the `-u/-r/-t` flags for locust's web UI. Keep the sampler
running for ~60s after the load stops — with pooling off, whether connections
drain or keep climbing is the difference between a plateau and a leak. With
pooling on, expect `DB_POOL_MAX_SIZE` connections to stay open afterwards;
that is the pool, not a leak.

The suite is worth running both ways, because the release is off by default and
a run that never enables it cannot see a bug in it:

```bash
.venv/bin/python -m pytest -q
DB_RELEASE_DURING_LLM=true .venv/bin/python -m pytest -q
```

To A/B, restart the app with `DB_RELEASE_DURING_LLM=true DB_POOL_MAX_SIZE=20`.
To reproduce the comparable-baseline runs, `POSTGRES_MAX_CONNECTIONS=300 docker
compose up -d db`.

## Why a mock and not a fake provider

`OPENROUTER_BASE_URL` points the app at `loadtest/mock_openrouter.py`, which
speaks OpenRouter's wire protocol. The SDK, the httpx connection pool, SSE
parsing, the forced-tool-call path and the timeouts all stay real; only the host
changes. A fake `LLMProvider` would have replaced exactly the layer worth
stressing.

The mock holds each call open for a configurable time (defaults 1s reply / 4s
extraction, the profile measured against the real models) because what the
application does *while waiting* is the entire subject. It reads the open slots
out of the extraction prompt and answers the first one, so it needs no session
state and every conversation converges — which is what gets finalization, and
its `save_turn` → `append_final_synthesis` double write, into the measurement.

Extraction quality is deliberately not modelled. This is a load test, not an
eval.

Cost: **$0**. `MOCK_FAILURE_RATE` returns 429s instead, for testing degradation
under throttling. For a real-model run, set `OPENROUTER_BASE_URL` back and point
both model variables at something cheap — 100 three-turn conversations on
`inclusionai/ling-2.6-flash` is roughly two cents.

## Two traps in measuring this app

A 200 does not mean the turn landed, so the locust user asserts more than status:

* **`chat/views.py` swallows two failures by design.** A `turn_index` mismatch
  and a lost `ConcurrentModificationError` race both fall through to a normal
  re-render. The harness parses `turn_index` out of the returned fragment and
  requires it to advance by exactly one.
* **An `LLMFailure` does not raise.** `TurnEngine.failed_turn` returns a canned
  apology and *still advances the turn counter*. Under throttling that reads as
  a clean run with excellent latency. The harness matches the apology string and
  counts it as a failure.

## Still open

* **Two `AsyncOpenAI` clients are constructed per request.**
  `conversation_detail` builds a fresh provider and a fresh
  `PgVectorKnowledgeBase` inside the POST branch, each with its own httpx pool,
  neither closed; `new_conversation` builds a third it never uses, since
  `TurnEngine.start` makes no LLM call. Peak file descriptors were 536 at 100
  users. Not the bottleneck, but the same shape of waste as the connection hold.
* **Nothing tests concurrent turns on the *same* conversation.** Each locust
  user drives its own, so the `select_for_update` path and the optimistic
  `turn_index` guard are never actually contended.
* **These are laptop numbers.** Locust, uvicorn, the mock and Postgres share one
  machine, so the latencies are this machine's. The connection counts are the
  transferable result.
