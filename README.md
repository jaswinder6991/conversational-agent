# Employee Return Coordinator

An AI-powered conversational platform that checks in with frontline employees before they return from extended leave. It confirms their return date, medical clearance, accommodation needs and manager follow-up preferences, and collects structured, validated data for HR.

It is the first workflow on a small, reusable conversational engine. Workflows are typed Python objects, the engine holds no business logic, and the same conversation runs from a text chat page or a live voice call without engine changes. A second workflow (an internal-mobility check-in about moving to another site in the same city) runs on the same engine, and conversations run in English or Spanish.

## Setup instructions

```bash
cp .env.example .env
# add your various keys
OPENROUTER_API_KEY
ELEVENLABS_API_KEY
DEEPGRAM_API_KEY

# create a python virtual env and install dependencies
python -m venv .venv && .venv/bin/pip install -r requirements.txt

#helper script to run the app. Needs docker daemon running. 
./run.sh
```

`run.sh` starts Postgres, waits for it to actually accept connections, applies migrations and serves the app. Then open **http://localhost:8000/** — that page links every entry point there is: both workflows, both languages, text and voice, and the admin. Nothing else needs to be memorised.

It is built from the workflow registry rather than a hardcoded list, so registering a third workflow makes it appear there with no edit to the page.

<details>
<summary>Docker Compose instead, or the individual commands</summary>

```bash
docker compose up -d db
docker compose run --rm web python manage.py migrate
docker compose up

# Seeding from the command line, if you'd rather not click:
docker compose run --rm web python manage.py seed_demo_conversation --employee-name David
docker compose run --rm web python manage.py seed_demo_conversation \
  --workflow internal_mobility_v1 --employee-name Priya --current-site "Zona Franca"
docker compose run --rm web python manage.py seed_demo_conversation --language es
```

The landing page's buttons post `workflow`, `employee_name` and any seed context to `/chat/new/`, which creates the conversation and redirects to it. It is a form rather than a link because it writes — as a GET it ran on a refresh, a link prefetch, or anything else that touched the URL, each one a conversation nobody started. That does mean it now needs a CSRF token, so the way to start one headlessly is `seed_demo_conversation` above rather than curl.

</details>

For the admin you need a login, since Django ships without one, once you do below you can login using user: admin, password: admin :

```bash
.venv/bin/python manage.py createsuperuser
```

Optionally, seed the knowledge base so the agent can answer policy questions from a source document. Skip it and everything else still works:

```bash
.venv/bin/python manage.py seed_policy_kb     # ~30s
```

**All AI platform keys are required, there is no keyless mode.** Deterministic fakes live only in the test suite (`tests/support/fake_llm.py`), where the whole suite runs with no key and no network. 

## How it works

Each workflow defines a set of typed slots that need to be collected. Every user turn goes through the conversation engine:

1. Determine which slots are still open, and which no longer apply.
2. Ask the model for the next thing to say.
3. Extract structured values from what the user said.
4. Validate them against the workflow's rules.
5. Update conversation state.
6. Persist the turn.

The same engine powers the web chat and the voice assistant. Nothing about a workflow is duplicated between them.

### Inspecting a conversation

The quickest view is the conversation page itself. Both the chat page and the voice call render a live slot panel showing every slot with its status, value and any pending clarification, updating as the conversation moves.

**http://localhost:8000/admin/** is the operator's view, with the full history behind that panel: slot state with retry counts, the message log, the event log (every slot transition, validation failure and LLM failure, in order), and the final structured output. Voice calls write the same rows, so this is also how you inspect a call after hanging up.

## Architecture

One turn, end to end. The same path runs whether the user typed or spoke:

```mermaid
sequenceDiagram
    autonumber
    participant T as Transport<br/>(chat POST / voice frame)
    participant R as ConversationRunner
    participant S as PersistenceStore<br/>(Postgres)
    participant E as TurnEngine<br/>(stateless)
    participant W as WorkflowDefinition<br/>(typed slots)
    participant K as KnowledgeBase
    participant L as LLMProvider

    T->>R: advance(conversation_id, user_text)
    R->>S: load_state + load_transcript
    S-->>R: ConversationState (slots, context, turn_index)
    R->>W: registry.get(state.workflow_name)

    R->>E: handle_turn(state, workflow, transcript)

    E->>W: re-run branch predicates
    Note over E,W: plan_turn() — no LLM call.<br/>open / known / candidate slots,<br/>+ why the last answer was rejected

    opt question detected (heuristic gate)
        E->>K: search(last user text)
        K-->>E: passages above score floor
    end

    par extraction dispatched first (slower)
        E->>L: extract_slots() — last 6 messages, forced tool call
        L-->>E: SlotExtractions + detected language
    and reply streamed (latency-critical)
        E->>L: stream_reply() — open slots + passages
        L-->>E: text chunks
        E-->>T: on_reply_chunk() — voice speaks from the first token
    end

    E->>W: validate each extracted value
    Note over E,W: apply_extractions() to a fixpoint —<br/>one sentence can open a slot and fill it
    E-->>R: TurnOutcome (new_state, agent_message, events, is_complete)

    opt nothing left to ask
        R->>W: build_output(state)
        R->>L: generate_final_synthesis
    end

    R->>S: save_turn() — row lock, turn_index must advance
    R->>S: append_final_synthesis() — after the save, never before
    R-->>T: TurnOutcome
```

`TurnEngine` never touches the database: state goes in, new state comes out. That is what lets an HTTP request and a long-lived voice process drive the same conversation row without sharing memory. The last two steps are ordered deliberately — see `ConversationRunner`.

What plugs into what. Each dashed edge is labelled with the protocol, because that is all the engine knows about:

```mermaid
flowchart TB
    CHAT["chat/<br/>Django + HTMX"] --> RUN
    VOICE["voice/<br/>pipecat pipeline"] --> RUN

    subgraph core["engine/ — no business logic, no Django, no vendor SDK"]
        RUN["ConversationRunner<br/>load → turn → finalize → save"]
        TE["TurnEngine<br/>stateless slot machine"]
        FIN[FinalizationEngine]
        RUN --> TE
        RUN --> FIN
    end

    TE -.->|WorkflowDefinition| WF
    TE -.->|LLMProvider| LLM
    FIN -.->|LLMProvider| LLM
    TE -.->|KnowledgeBase| KB
    RUN -.->|PersistenceStore| DB

    subgraph impls["swappable implementations, each behind one protocol"]
        WF["workflows/<br/>employee_return_v1<br/>internal_mobility_v1"]
        LLM["llm_providers/<br/>OpenRouter + all prompts"]
        DB["persistence_django/<br/>Django ORM (+ in-memory fake)"]
        KB["knowledge_pgvector/<br/>policy chunks, optional"]
    end
```

Imports only ever run upward — nothing under `engine/` imports anything in the bottom row. It is also why the test suite runs with no database and no API key: swap two boxes for fakes and the top half is unchanged.

**`engine/`** Core conversation engine. Implements the slot state machine, determines which information is still missing, applies workflow rules, validates extracted values and produces the next turn. Unaware of business workflows, UI or storage. `ConversationRunner` is the single entry point both transports use: load state, run the turn, finalize if complete, save.

**`workflows/`** Workflow definitions. Each declares its slots, branching rules, validators and output generation. Adding a workflow requires no engine changes; `tests/engine/test_no_business_logic_leak.py` fails the build if `engine/` ever imports one.

**`llm_providers/`** LLM abstraction and all prompt construction. One adapter over OpenRouter's OpenAI-compatible API. Each turn makes two calls, a streamed reply and a structured extraction, run concurrently.

**`persistence_django/`** Database adapter. Converts conversation state to and from three tables (conversation, messages, events). An in-memory implementation of the same protocol lets the engine run with no database.

**`knowledge_pgvector/`** Optional retrieval over a policy document, stored as embeddings in Postgres via pgvector. See "RAG".

**`chat/`** Django and HTMX frontend. Provides the text chat interface and forwards every user message through `ConversationRunner`. The same form posts to the same URL with or without JavaScript.

**`voice/`** Pipecat integration. Handles WebRTC, VAD, speech-to-text and text-to-speech. Instead of using Pipecat's LLM component, the pipeline delegates conversation decisions to `ConversationRunner`, so chat and voice execute exactly the same workflow against the same database row.

### The slot machine

A workflow declares slots as typed Pydantic fields, each with a validator and a branch predicate. Every turn, the engine recomputes which slots are still open, sends them to the model, and runs the workflow's validators over whatever comes back.

Each slot sits in one of six states:

| Status | Means | How it gets there |
|---|---|---|
| `OPEN` | still to ask | starting state, or a branch reopened it |
| `FILLED` | value recorded | extracted and accepted by the validator |
| `NEEDS_CLARIFICATION` | asked, not resolved | ambiguous answer, or one the validator rejected |
| `DEFERRED` | given up on | too many failed attempts |
| `REFUSED` | employee declined | no retry |
| `NOT_APPLICABLE` | doesn't apply | a branch predicate said so |

The value of this shape is that ambiguity, refusals, invalid answers, branching and topic changes are one mechanism rather than five special cases. Three behaviours follow from it:

- A rejected value carries its reason into the next prompt, so the agent explains what was wrong instead of repeating the question.
- Branch predicates re-run every turn and flip relevance in either direction, so an employee who changes their mind reopens a slot that had closed.
- Filled slots stay revisable. "Actually, push my return to the 15th" re-fills `return_date` four turns later. Only `NOT_APPLICABLE` and `REFUSED` close a slot permanently.

Extractions apply repeatedly until nothing changes, because one utterance can open a slot and fill it in the same turn. "No, and I'd rather not say why" answers `open_to_transfer` and refuses `decline_reason`, which the first half of the sentence just made relevant.

### Two workflows, one engine

Both workflows use the same engine, which is stateless and unaware of either.

| | `employee_return_v1` | `internal_mobility_v1` |
|---|---|---|
| Purpose | Check-in before returning from extended leave | Gauge interest in moving to another site in the same city |
| Slots | 10 (8 on the median path) | 7 |
| Branching | `accommodation_details` opens when its parent is True; `return_delay_reason` opens on a value, not a yes/no | `decline_reason` opens when its parent is False; `support_details` is a two-level chain |
| Derived output | `return_status` from a date comparison; `manager_follow_up` flags anything unresolved | `mobility_status` three-way; `recruiter_follow_up` narrower, since a decline with a reason needs no human |

### Data validation

Every slot owns its own validator. Validators normalize model output into typed values and reject invalid answers before they reach the workflow. `workflows/common.py` covers booleans, dates within a window, bounded integers, closed vocabularies and phone numbers.

Validation failures become clarification requests rather than failing the conversation. The rejection message is written to `SlotState.last_error` and carried into the next turn's prompt, so the agent can say what was wrong. Every message is phrased to be read aloud.

Two checks deliberately sit elsewhere. Contradictions spanning two slots (a return date a fortnight out with clearance still missing) can't be seen by a single-value validator, so they land in `build_output` as a `review_flags` list rather than an objection. And a value can be the right shape but still wrong, so slots marked `readback` are repeated back to the employee for confirmation before the conversation can complete.

### RAG

Off unless you seed it. With an empty table, retrieval returns nothing and the agent answers as before.

Seeding is a one-time script. `manage.py seed_policy_kb` reads the PDF committed in `knowledge_pgvector/documents/`, splits it into overlapping chunks, embeds each one, and writes them to the `PolicyChunk` table. It takes about 30 seconds and needs `OPENROUTER_API_KEY`. Re-run it with `--replace` to rebuild, or point it at another document with `--pdf` and `--title`. Only retrieval runs during a conversation.

Scores are highest in Spanish, so that is the better demo:

> **user:** ¿qué es exactamente el alta médica y quién me la da?
> **agent:** El alta médica es el documento que confirma que estás recuperado y listo para volver al trabajo, te lo emite el médico o la entidad de salud que te ha estado tratando durante tu baja. Dicho esto, lo importante ahora es que confirmemos tu vuelta…

Employees ask questions back. In a recorded call, asked about medical clearance, the caller replied "what is that? where do I get it?" and the agent answered from training data, which for one country's sick-leave rules is a guess. Retrieval feeds the reply only, never extraction: the record is built from what the employee said, and a policy document is not evidence about them.

The corpus is the UGT *Guía de Incapacidad Temporal*, a Spanish union guide covering *alta médica*, *recaída* and *incapacidad parcial*. Third-party copyright, committed so the demo is reproducible.

How it behaves:

- **A heuristic decides whether to search, not a model.** Most turns are plain answers where a lookup only adds latency. A question mark or opening question word gates it (`knowledge_pgvector/gate.py`, accent-folded because transcribed speech drops accents).
- **The similarity floor is measured.** Off-topic questions peak at 0.27 against this corpus; on-topic ones run 0.29 to 0.63. The floor sits at 0.30. The prompt is the second filter, telling the model to decline rather than stretch a weak extract.
- **Cross-lingual retrieval works, with less headroom.** The corpus is Spanish. On four matched questions, the Spanish wording scores 0.54 to 0.61 and the English wording 0.37 to 0.49 against the same passages. Both clear the floor, so English chat is grounded too, but an English question near the edge of the document's subject matter is the first to fall through and be answered ungrounded.

Retrieval cannot fail a conversation. An unseeded table, a missing extension or a timed-out embedding call each return no passages and the call continues. The event log records `KNOWLEDGE_RETRIEVED` with the cited sources and top score.

## Configuration

| Variable | Required? | Default | Purpose |
|---|---|---|---|
| `OPENROUTER_API_KEY` | **Yes** | *(empty)* | OpenRouter API key. There is no keyless mode. |
| `LLM_PROVIDER` | No | `openrouter` | The only supported value. An unknown value fails at startup rather than degrading silently. |
| `OPENROUTER_REPLY_MODEL` | No | `anthropic/claude-haiku-4.5` | Model for the streamed reply. |
| `OPENROUTER_EXTRACTION_MODEL` | No | `anthropic/claude-sonnet-5` | Model for extraction and the final synthesis. |
| `OPENROUTER_MODEL` | No | *(unset)* | Sets both of the above at once. The per-call variables win over it. |
| `EMBEDDING_MODEL` | No | `openai/text-embedding-3-small` | 1536 dims. Changing it needs a migration and a re-seed. |
| `KNOWLEDGE_MIN_SCORE` | No | `0.30` | Similarity a passage must clear to reach the prompt. |
| `DEEPGRAM_API_KEY` | Voice only | *(empty)* | Speech-to-text. Not read by any Django view. |
| `ELEVENLABS_API_KEY` | Voice only | *(empty)* | Text-to-speech. |
| `DEEPGRAM_MODEL` | No | `nova-3` | |
| `DEEPGRAM_LANGUAGE_MODE` | No | `multi` | `multi` transcribes any of nova-3's ten languages and switches within an utterance, which is what lets a caller change language mid-call. `fixed` pins it to the starting language. |
| `ELEVENLABS_VOICE_ID` / `ELEVENLABS_MODEL` | No | Sarah / `eleven_flash_v2_5` | Voice ids are per-account; `python -m voice.preflight` lists yours. |
| `LLM_TIMEOUT_SECONDS` | No | `30` | Per-call timeout. The SDK default is 600s, which is fatal on a live call. |
| `VOICE_VAD_STOP_SECS` | No | `0.8` | Silence before VAD calls the end of a turn. Silero's default of 0.2s cuts people off mid-sentence. |
| `VOICE_TURN_FALLBACK_SECS` | No | `4.0` | Run a turn anyway if a transcript has been buffered this long with no end-of-turn signal. |
| `DJANGO_SECRET_KEY` | Production only | dev placeholder | Django's signing key. |
| `DJANGO_DEBUG` | No | `true` | |
| `DJANGO_ALLOWED_HOSTS` | Only if not using `docker compose`/`localhost` | `*` | Comma-separated. |
| `POSTGRES_DB` / `POSTGRES_USER` / `POSTGRES_PASSWORD` | No | `employee_return` | Set to match between the `db` and `web` services by `docker-compose.yml`. |
| `POSTGRES_HOST` / `POSTGRES_PORT` | No | `localhost` / `5432` | `localhost` so host-run processes reach the compose-managed Postgres; `docker-compose.yml` overrides it to `db` inside the container. |

Conversation language is not in this table because it is per conversation, not per deployment (`context["language"]`). The text path needs only `OPENROUTER_API_KEY`.

## Voice path

```bash
python -m voice.preflight                # verify keys before dialling
./run.sh                                 # then click "Voice" on the landing page
```

`voice.preflight` checks Postgres, OpenRouter, Deepgram and ElevenLabs, and reports whether the configured voice exists in your account. Run it first: inside a live WebRTC session, a rejected key and a missing voice id both present as "the bot never says anything".

A call is a page in the app (`/chat/<id>/voice/`), not a separate tool. The browser side is plain `RTCPeerConnection` with no client SDK. Signalling is a single POST to `/api/offer`, sent after ICE gathering completes.

Voice only differs at the edges. Note what is absent: there is no LLM service in the pipeline.

```mermaid
flowchart LR
    subgraph pipe["one pipecat Pipeline per call"]
        direction LR
        IN["transport.input()<br/>WebRTC + Silero VAD"]
        STT["Deepgram STT<br/>nova-3, multi-language"]
        UT["UserTurnProcessor<br/>decides the turn ended"]
        CEP["ConversationEngineProcessor<br/>sits where an LLM service would"]
        TTS["ElevenLabs TTS"]
        OUT["transport.output()"]
        IN --> STT --> UT --> CEP --> TTS --> OUT
    end

    CEP -->|"runner.advance(on_reply_chunk)"| RUN[ConversationRunner]
    RUN -->|text chunks| CEP

    RUN --> PG[(Postgres)]
    PG --> PANEL["transcript + slot panels<br/>poll transcript.json, 1s"]
```

`ConversationEngineProcessor` emits exactly the frames a pipecat LLM service would, which is why TTS still starts speaking on the first sentence. Chat is this picture with the media stages deleted and no `on_reply_chunk` — same runner, same workflow, same row.

The transcript and slot panels beside the call poll `/chat/<id>/transcript.json` once a second and read Postgres, not the audio pipeline. Every turn is persisted before the agent finishes speaking it, so the same panels work for both surfaces and a voice call on a conversation you started by typing already has its history.

`python -m voice.bot --conversation-id <uuid>` runs the same call against pipecat's playground, which exposes the frame and metrics view a product UI has no business showing.

**Turn-taking** is the subtlest part. Deepgram finalises a transcript whenever its endpointing threshold is met, so one sentence with a natural pause ("I'll be back on… the 15th") arrives as two or three frames. Running a turn per frame answers stale fragments seconds later. So `ConversationEngineProcessor` accumulates transcripts and runs a turn only on an end-of-turn signal from `UserTurnProcessor`. A pipeline missing that stage transcribes and never replies, silently, so `tests/voice/test_pipeline_wiring.py` asserts it is wired. `VOICE_TURN_FALLBACK_SECS` runs the turn anyway if no signal arrives: late is recoverable, mute is not.

**A note on nltk.** pipecat imports nltk, which ships a CWE-427 guard blocking any module that resolves underneath the current working directory. With the virtualenv inside the repo that describes every installed package, so importing pipecat from the project root fails. `voice/__init__.py` detects that specific misdetection and disables the guard only then. Creating the virtualenv outside the project avoids it entirely.

## Scaling

Text scales like an ordinary web app. `TurnEngine.handle_turn` is a pure function with nothing surviving between requests, so any worker can serve any turn. Concurrency is settled by the store: `save_turn` takes a row lock and rejects a `turn_index` that does not advance, so a double-submitted turn cannot be applied twice and no sticky sessions are needed.

Correctness and cost are separate problems there, though. That guard runs *after* the turn's model calls, so a duplicate is rejected having already spent four seconds and two OpenRouter calls. `chat.models.TurnClaim` is the cheap half: an atomic insert on `(conversation, turn_index)` taken before the engine runs, which is the idempotency key for a chat turn. It is derived on the server rather than sent by the client — "advance conversation C from turn N" is the whole identity of the intent and both halves are already in the request — so nothing about the request contract changes and a client that has never heard of it is still deduplicated. A claim carries a lease so a process that dies mid-turn does not wedge the conversation, and is released outright if the turn fails and writes nothing. The store guard remains the arbiter: the voice pipeline writes to the same conversation without taking a claim.

Voice does not. A call is a long-lived media session holding a WebRTC connection, a VAD model and open STT/TTS streams, so capacity is concurrent calls times per-bot memory, and the deployment shape is a bot-runner spawning a process per call. What keeps that affordable is that the bot holds no conversation state: everything durable is written to Postgres each turn, so a crashed bot loses the audio session, not the conversation.

What ships here is the demo shape. The app runs each call's media in the same event loop as the web server, which is right for one or two concurrent calls and wrong past that. Splitting them is a deployment change, not a code change: the call is `voice/session.py::run_call` either way, and `python -m voice.bot` is already the process-per-call version.

## Key design decisions

**Derived outputs are not asked.** `return_status` (`scheduled`/`delayed`/`overdue`/`unknown`) comes from comparing the final `return_date` to an `expected_return_date` seeded in context. `manager_follow_up` is true if the employee asked for a callback, if a yes/no slot resolved to the concerning answer, or if one never resolved at all. An unanswered question needs a human look, not a default "no".

**Unknown is distinct from no.** `requires_accommodation` and `medical_clearance` are `bool | None`. `None` means the employee never gave a clear answer after retries. Coercing that to `False` would hide exactly the conversations HR most needs to see.

**Slots stay revisable after being filled.** A delayed return date is the same slot getting a second answer, not a new question. This is the main reason the engine is a slot machine rather than a node graph: a graph needs either a revise-anything tool at every node or edges from everywhere back to everywhere.

**Speaking and extracting are two concurrent LLM calls.** A single forced tool call returning both prose and structure is the obvious design and a latency trap, because forcing a tool call suppresses natural text, so nothing can be said until the whole JSON is generated. Measured on a real transcript: time-to-first-token about 1.0s for the reply and 4.1s for the extraction. Serialising them costs roughly three seconds of dead air per voice turn. Only the reply is on the critical path; extraction updates state for the next turn.

**Each half of a turn runs on its own model.** The reply is latency-critical and low-stakes; extraction is correctness-critical and off the critical path. So the reply runs on Haiku and extraction on Sonnet, each routed to the cheapest model that meets its requirement.

**The engine and persistence store are async.** A voice pipeline drives the engine from inside an event loop, where a synchronous SDK blocks audio and Django refuses ORM calls outright. The Django adapter wraps its sync bodies with `sync_to_async(thread_sensitive=True)`, which is the only correct way to run a locked transaction from an event loop, since Django has no async `transaction.atomic` or `select_for_update`. Views stay sync and bridge with `async_to_sync`.

**One web framework, in one process.** Voice signalling is an async Django view. The piece that needs an event loop is the media pipeline, which is a background task, not a routing concern. What matters for production is process shape, not framework.

**Conversations have a language, not the deployment.** A conversation runs in whatever `context["language"]` says, defaulting to English. Slot values are normalised regardless of language, so a date is an ISO date and a yes/no is a boolean whatever it was said in. Free text keeps the employee's own words. The summary is written in English, because it is read by an operations team triaging a queue. Adding a language is one `opening_messages` entry per workflow plus a Deepgram code. The starting language only dictates the greeting; the employee can switch mid-conversation, and the change is persisted as a `LANGUAGE_CHANGED` event so it survives the next page load.

**LLM provider is OpenRouter** so the model is a config change rather than a code change. That payoff was the single highest-impact change made to this project, and it was one line. Six tool-calling models were run against an identical transcript and the real prompts:

| model | TTFT (median) | extraction (median) | slots correct |
|---|---|---|---|
| `anthropic/claude-haiku-4.5` | **0.91s** | **1.78s** | 9/9 |
| `deepseek/deepseek-v4-flash` | 3.63s | 35.05s | 9/9 |
| `google/gemini-3.6-flash` | — | — | *malformed tool call* |
| `google/gemini-3.5-flash-lite` | — | — | *malformed tool call* |
| `openai/gpt-oss-120b` | — | — | *malformed tool call* |
| `qwen/qwen3.7-flash` | — | — | *provider error* |

Same prompts, same transcript, same code: 4x on time-to-first-token and roughly 20x on extraction for one environment variable. Three of the six could not produce a valid extraction against the tool schema at all. This is one transcript, not an eval harness; see improvements. Those figures, and the 1.0s above, were measured under OpenRouter's default routing, which is what the next paragraph changes.

**The reply is routed by latency, not price.** OpenRouter serves one model from several providers and balances on cost by default. On the same prompt and the same model, interleaved runs reached the first token in 1.22s median with a 2.06s tail; asking for the lowest-latency provider instead gave 0.57s median across a 0.48–0.71s spread. On a call the tail is what gets noticed, because a caller hears an inconsistent pause rather than an average one. This applies to the reply only. Extraction forces a tool call and provider support for forcing varies, so routing it by speed risks landing on one that ignores the forcing, which trades a slow record for a wrong one.

**Failures degrade rather than crash.** A failed reply loses the turn and the user is asked again. A failed extraction leaves slots unchanged. A failed final synthesis still writes the structured output and records the failure, because the turn marking the conversation complete has already committed and raising would strand it with no output and no retry path.

## Testing

```bash
pip install -r requirements-dev.txt

pytest        # 171 tests. No DB, no network, no API key, no audio devices.

# All 202, including the suites that need a real Postgres:
docker compose up -d db
DJANGO_SETTINGS_MODULE=config.settings POSTGRES_HOST=localhost POSTGRES_PORT=5432 pytest
```

The split is deliberate. `DJANGO_SETTINGS_MODULE` is left unset in `pyproject.toml`, so if anything under `engine/` grows a Django import the bare run fails. No test makes a network call or needs an API key; providers are injected directly.

Tests cover engine behaviour, branching, validation and its feedback path, the voice pipeline, the HTMX adapter, retrieval gating, and database concurrency.

Two are less obvious. An import-graph test enforces the engine/business-logic boundary mechanically. And several tests assert on the prompt text rather than on engine state, because a scripted fake returns its script regardless of what it was asked, so it cannot catch a prompt that fails to ask for something.

## Future improvements

- **Asynchronous Persistence for Scalability.** Currently, all DB updates happen synchronously during a user turn, which slows down responses. By decoupling DB writes into a background task queue—using something like Celery—we can keep the chat interaction synchronous and responsive. This avoids race conditions, ensures each turn is correctly tied to its conversation, and allows the system to scale with a large number of parallel conversations.
- **Evaluation harness.** Fixed transcripts per workflow, replayed against candidate models, scored on extraction accuracy, failure rate and turns-to-completion. `ConversationEvent` already records every slot transition, so runs are scoreable without a human reading transcripts. This is what would turn model choice from judgement into measurement.
- **Typed workflow context.** `ConversationState.context` is an untyped dict, so a missing `employee_name` is a `KeyError` at conversation start. A `context_model` on `WorkflowDefinition` would let seed entry points build context by introspection and fail loudly at the boundary.
- **A third workflow with a different shape.** Both existing workflows ask questions and record answers. One where an earlier answer decides whether a later question is legal at all would test whether the slot machine generalises, and is the case where a node graph would win.
- **Streaming replies in chat.** The seam exists: `ConversationRunner.advance` takes an `on_reply_chunk` callback that voice already uses. Chat waits for the finished text.
- **Authentication, retention and deletion.** This stores medical clearance against named employees, which is GDPR Article 9 data. `/chat/<uuid>/` is unauthenticated, nothing expires, and transcripts reach third-party processors that need a DPA and a no-retention setting.
- **Telephony.** Employees on leave are reached by phone, not a link. Pipecat ships carrier serializers and the swap is in `voice/session.py`, but narrowband audio is materially harder to transcribe and would need STT retuning, and outbound dialling brings answering-machine detection, retry policy and calling-hours rules.
- **A bot-runner for voice.** `voice/bot.py` is one process per call, which is the right unit but not an orchestrator. Bots are already stateless, so the engine needs no changes.
- **Better retrieval.** Chunking follows character counts rather than the document outline, and there is no re-ranking pass. Retrieval also only answers what the employee asks; it does not look up their actual case in an HR system of record.
- **Language detection without the one-turn lag.** A switch is only learned through the extraction call, so on voice there is one turn where speech-to-text is right and stored state is stale. Deepgram returns a detected language per utterance, which would close it.
