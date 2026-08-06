# Employee Return Coordinator

An AI-powered conversational platform that proactively checks in with frontline employees before they return from extended leave — confirming their return date, medical clearance, accommodation needs, and manager follow-up preferences — while collecting structured, validated data for HR.

It is the first tenant of a small, reusable conversational engine — not the whole of it. Workflows are typed Python objects, the engine contains no business-specific logic, and the same conversation can be driven from a text chat page or a live voice call with zero changes to the engine. A second workflow (an internal-mobility check-in about moving to another site in the same city) runs on the same engine to prove that, and conversations run in English or Spanish.

## Setup instructions

```bash
cp .env.example .env
# add your key — the app talks to a real model, there is no keyless mode
echo "OPENROUTER_API_KEY=sk-or-..." >> .env

python -m venv .venv && .venv/bin/pip install -r requirements.txt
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

Conversations can also be started straight from a URL — this is what the landing page links to: `/chat/new/?workflow=internal_mobility_v1&employee_name=Priya&current_site=Zona+Franca&language=es`

</details>

For the admin you need a login, since Django ships without one:

```bash
.venv/bin/python manage.py createsuperuser
```

**An `OPENROUTER_API_KEY` is required; there is no keyless mode.** Deterministic fakes live only in the test suite (`tests/support/fake_llm.py`), where the whole suite runs with no key and no network. Shipping a keyword-matching fake as a runnable default would mean a second conversation engine living outside `engine/`, and a documented quick-start that shows a reviewer a rigid keyword bot rather than the actual system.

### Inspecting a conversation

**http://localhost:8000/admin/** (log in with the superuser above) is the operator's view of the system, and the quickest way to see what the engine actually did. Each `Conversation` renders:

- **Slot state** — every slot with its status colour-coded (`filled`, `open`, `needs_clarification`, `deferred`, `refused`, `not_applicable`), its value, and its retry count. This is the state machine, and it is the thing worth looking at: it shows *why* a conversation ended where it did.
- **Messages** and the **event log** — every slot transition, validation failure and LLM failure, in order, with the turn it happened on.
- **Structured output** — the final validated JSON.

Voice calls write to the same rows, so the admin is also how you inspect a call after hanging up.

## Configuration

Everything in `.env.example` — nothing configurable lives outside it. Only one variable needs a human decision; the rest already have working defaults.

| Variable | Required? | Default | Purpose |
|---|---|---|---|
| `OPENROUTER_API_KEY` | **Yes** | *(empty)* | OpenRouter API key. Required — there is no keyless mode. |
| `LLM_PROVIDER` | No | `openrouter` | The only supported value. The seam exists so a second provider is a config change; an unknown value fails loudly at startup rather than silently degrading. |
| `OPENROUTER_MODEL` | No | `anthropic/claude-haiku-4.5` | Any tool-calling-capable OpenRouter model id — swapping this is a config change, not a code change. Chosen by measurement, not preference; see design decisions. |
| `DEEPGRAM_API_KEY` | Voice only | *(empty)* | Speech-to-text. Not read by any Django view. |
| `ELEVENLABS_API_KEY` | Voice only | *(empty)* | Text-to-speech. |
| `DEEPGRAM_MODEL` | No | `nova-3` | |
| `DEEPGRAM_LANGUAGE_MODE` | No | `multi` | `multi` transcribes any of nova-3's ten multilingual languages and switches within an utterance, which is what lets a caller change language mid-call. `fixed` pins speech-to-text to the language the conversation started in. |
| `ELEVENLABS_VOICE_ID` / `ELEVENLABS_MODEL` | No | Sarah / `eleven_flash_v2_5` | Voice ids are per-account — `python -m voice.preflight` lists yours. A flash model trades a little quality for latency, the right trade inside a live call. |
| `LLM_TIMEOUT_SECONDS` | No | `30` | Per-call timeout. The SDK default is 600s, which is survivable for text and fatal on a live call. |
| `VOICE_VAD_STOP_SECS` | No | `0.8` | Silence before VAD calls the end of a turn. Silero's own default is 0.2s, which cuts people off mid-sentence. Lower is snappier, higher is less interrupt-y. |
| `VOICE_TURN_FALLBACK_SECS` | No | `4.0` | Safety net: run a turn anyway if a transcript has been buffered this long with no end-of-turn signal. |
| `DJANGO_SECRET_KEY` | Production only | dev placeholder | Django's cryptographic signing key. |
| `DJANGO_DEBUG` | No | `true` | Django debug mode. |
| `DJANGO_ALLOWED_HOSTS` | Only if not using `docker compose`/`localhost` | `*` | Django `ALLOWED_HOSTS`, comma-separated. |
| `POSTGRES_DB` / `POSTGRES_USER` / `POSTGRES_PASSWORD` | No | `employee_return` / `employee_return` / `employee_return` | Match between `db` and `web` services automatically via `docker-compose.yml`; only matters if you're pointing at a different Postgres instance. |
| `POSTGRES_HOST` / `POSTGRES_PORT` | No | `localhost` / `5432` | `localhost` so host-run processes (pytest, `run.sh`, `voice/preflight.py`) reach the compose-managed Postgres. `docker-compose.yml` overrides it with the `db` service name inside the web container, so one value works for both. |

The conversation *language* is not in this table on purpose: it is per conversation rather than per deployment (`context["language"]`), because two employees of the same company do not necessarily share one — and it can change while the conversation is happening. Only the speech-to-text mode above is a deployment choice.

The text path needs only `OPENROUTER_API_KEY`. The Deepgram and ElevenLabs keys are read only when a call starts (`voice/pipeline.py`) — no Django view touches them, so chat runs fully without them.

## System architecture overview

```
                         ┌──────────────────────┐
                         │  engine/ (platform)  │   zero business logic,
                         │  TurnEngine, slots,  │   zero imports from
                         │  events, registry    │   workflows/providers/UI
                         └──────────┬───────────┘
                                    │ WorkflowDefinition, LLMProvider, PersistenceStore
                    ┌───────────────┼────────────────────┐
                    │               │                    │
          ┌─────────▼────────┐ ┌────▼──────────┐ ┌────────▼────────────┐
          │ workflows/       │ │ llm_providers/│ │ persistence_django/ │
          │ employee_return  │ │ OpenRouter    │ │ Django ORM adapter  │
          │ internal_mobility│ │ provider      │ │ + in-memory fake    │
          │ (typed slots)    │ │               │ │                     │
          └──────────────────┘ └───────────────┘ └─────────────────────┘
                    ▲                                      ▲
         ┌──────────┴──────────┐                ┌──────────┴───────────┐
         │ chat/               │                │ voice/               │
         │ Django + HTMX,      │                │ pipecat process,     │
         │ server-rendered     │                │ one per call         │
         └─────────────────────┘                │ Deepgram + ElevenLabs│
                                                └──────────────────────┘
```

`engine/` is the only package that matters for "is this a reusable platform, not a chatbot": `TurnEngine.handle_turn` is a pure function — `ConversationState in → ConversationState out` — with no DB, no session, no in-memory object surviving between calls. `chat/` and `voice/` are two independent transports that both call the same `TurnEngine` + `PersistenceStore`; neither knows the other exists. A test (`tests/engine/test_no_business_logic_leak.py`) mechanically asserts `engine/` never imports from `workflows/`, `llm_providers/`, `chat/`, or `voice/`, rather than relying on that being true by convention.

### Where the code runs

| Command | What it starts |
|---|---|
| `./run.sh` → `uvicorn app:application` | The application. `app.py` is a FastAPI app that owns `/api/offer` (WebRTC signalling) and mounts Django underneath it, so chat, voice and the admin are one process on one port. |
| `manage.py seed_demo_conversation` | A custom management command (`persistence_django/management/commands/`) that creates one conversation and prints its URL. |
| `python -m voice.bot` | One call in a standalone process, against pipecat's development playground. Not needed to use the app — kept as a debugging surface, and as the shape production would actually take (see "Scaling"). |

`manage.py runserver` still works but serves only the Django half: `/api/offer` is a FastAPI route, so a voice call started under `runserver` gets a 404 from the signalling endpoint.

A call is the same call either way. `voice/session.py::run_call` builds the transport, pipeline and greeting; `voice/server.py` and `voice/bot.py` differ only in how the connection arrives and in which of them owns Ctrl-C.

Workflows register themselves by import: `chat/apps.py` imports `workflows.employee_return.definition` in `AppConfig.ready()`, and `voice/bot.py` imports it directly. That is the only place a concrete workflow module is named — `engine/` only ever does `registry.get(name)`.

### Two workflows, one engine

`workflows/employee_return/` and `workflows/internal_mobility/` are separate tenants of the same platform. The second was added to test the claim the first one makes — and adding it cost five files (`slots.py`, `sites.py`, `output.py`, `definition.py`, tests) plus one import line in `chat/apps.py`. **No file under `engine/` changed.**

| | `employee_return_v1` | `internal_mobility_v1` |
|---|---|---|
| Purpose | Check-in before returning from extended leave | Gauge interest in moving to another site in the same city |
| Slots | 10 (7 on the median path) | 7 |
| Branching | `accommodation_details` and `weekly_hours` open when their parent is **True**; `return_delay_reason` opens on a *value*, not a yes/no | `decline_reason` opens when its parent is **False**; `support_details` is a two-level chain |
| Derived output | `return_status` from a date comparison; `manager_follow_up` flags anything unresolved | `mobility_status` three-way; `recruiter_follow_up` deliberately narrow — a decline *with* a reason needs no human |

The inverse branch is the interesting one. `employee_return` only ever opens a child slot when its parent is true, so the engine could in principle have been fitted to that shape. `decline_reason` opens on `open_to_transfer is False`, and the engine handles it without knowing the difference — it re-evaluates predicates each turn and flips `NOT_APPLICABLE` in whichever direction they moved.

Adding the second workflow immediately found a real engine bug (see "A slot can be opened and filled in the same turn" under design decisions), which is the honest argument for doing it: a platform with one tenant is an assertion, not a fact.

### Languages

A conversation runs in the language its `context["language"]` says, defaulting to English. Spanish is wired end to end: the agent speaks it, Deepgram transcribes it (`nova-3` supports `es` directly — no model change), and ElevenLabs' `eleven_flash_v2_5` is already multilingual.

Three things stay fixed regardless of language, and each is a deliberate choice:

- **Slot values are normalised.** A date is an ISO date and a yes/no is a real boolean, whatever language it was said in — so `build_output` and every validator work unchanged.
- **Free text keeps the employee's own words.** `support_details` from a Spanish conversation is stored in Spanish. Closed vocabularies are the exception, and normalise: `one_of` folds accents before matching, so "mañanas" and a transcription that lost the tilde both land on `morning`. Translating an employee's account of why they need an accommodation would put words in their mouth on a record about them.
- **The summary is written in English.** The conversation is for the employee; the summary and the structured record are for an operations team triaging a queue, and a queue of summaries in mixed languages is not triageable. See `llm_providers/prompts.py::OPERATOR_LANGUAGE`.

Adding a language is one entry in each workflow's `opening_messages` plus, for voice, one line in `voice/pipeline.py::_DEEPGRAM_LANGUAGES`. The greeting is the only string a human has to translate — everything else is instructed.

**The language is where the conversation *starts*, not what it is stuck with.** Answer in the other language, or just ask ("can we do this in Spanish?"), and it follows — on both surfaces, mid-conversation.

That works because of two mechanisms doing different jobs. The reply prompt is rebuilt every turn and tells the model to follow whoever it is talking to, which handles the *current* turn. Extraction reports the change on `SlotExtractions.language`, which `TurnEngine` writes to `context["language"]` and records as a `LANGUAGE_CHANGED` event — that is what makes it stick. Both are needed: chat holds no state between requests, so a switch that is never written down survives exactly one turn and reverts on the next page load.

Language is deliberately **not** a slot. It is a property of the conversation rather than an answer a workflow asked for: no workflow declares it, every conversation has one, and it has no business appearing in a workflow's structured output. Making it a slot would also subject it to the slot lifecycle — retried when unresolved, deferred after too many attempts — which is meaningless for something nobody is being asked.

On voice, the piece that had to change was speech-to-text. ElevenLabs `eleven_flash_v2_5` is already multilingual and the prompt is already per-turn, but Deepgram is configured once when the pipeline is built and a call cannot rebuild it mid-stream. Pinning it fails worse than it sounds: a caller greeted in English who answers in Spanish is transcribed as *garbage*, not merely answered in the wrong language, so the engine extracts nothing from the noise. `nova-3` with `language=multi` transcribes either language and switches within an utterance. `DEEPGRAM_LANGUAGE_MODE=fixed` pins it back for a genuinely single-language deployment, which buys a small accuracy edge from a dedicated model.

The one thing that cannot adapt is the greeting: it is spoken before the employee has said anything, so *someone* has to choose it. That is the only reason the landing page asks.

### The engine mechanism

Each workflow declares typed **slots** (Pydantic fields with a validator and a branch predicate). Every turn the engine recomputes which slots are still open, then makes two LLM calls against the same transcript — one streams the reply, one extracts structured values (see "Speaking and extracting are two LLM calls" below) — and runs the workflow's validators over whatever comes back. A slot that fails validation or comes back ambiguous becomes `NEEDS_CLARIFICATION` (retried up to a limit, then `DEFERRED`); an explicit refusal becomes `REFUSED` immediately with no retry; a slot whose branch predicate goes false becomes `NOT_APPLICABLE`. Ambiguous answers, incomplete answers, topic changes, and refusals all reduce to this one mechanism instead of four bespoke handlers — see `engine/turn.py`.

Slots stay **revisable** even after being filled (e.g. a delayed return date is just the `return_date` slot getting a second, later answer) — they only become permanently closed on `NOT_APPLICABLE` or `REFUSED`.

`ConversationRunner.advance` (`engine/conversation.py`) is the single door both adapters go through: load state → run the turn → finalize if complete → save. The ordering inside it is deliberate and documented there, and it exists exactly once rather than once per transport.

### Data validation

Every slot carries a validator. The engine never inspects a slot's name or guesses at a type — `SlotDefinition.validate_value` is a callable that returns a cleaned value or raises, and `workflows/common.py` holds the ones these two workflows share. A workflow is free to declare a slot whose validator rejects everything they accept; `engine/` neither knows nor cares.

There are five kinds, and they exist separately because they catch different failures:

| Kind | Helper | Used by | Catches |
|---|---|---|---|
| Yes/no coercion | `to_bool` | most slots | a whole answer arriving where a boolean belongs; `"sí"` |
| Temporal window | `date_within(before, after)` | `return_date`, `earliest_available_date` | a wrong year — the one date failure that is otherwise well-formed |
| Bounded number | `bounded_int(low, high)` | `weekly_hours`, `max_commute_minutes` | speech-to-text turning "forty" into 4014 |
| Closed vocabulary | `one_of(choices, synonyms)` | `shift_preference`, `preferred_site` | a *plausible* wrong answer |
| Format + normalise | `to_phone()` | `callback_number` | a dropped digit |

The one worth dwelling on is **closed vocabulary**, because it is the only place a language model's mistake arrives looking exactly like a correct answer. A malformed date is obviously malformed. Ask a model which of four Barcelona sites someone picked and it will produce a real-sounding neighbourhood the company has no building in — and every layer downstream would accept it. Membership in a fixed list is the only check that fires. It also refuses to guess: an answer matching two options is rejected, not resolved to the first.

**Validation has to be able to explain itself.** A slot that fails validation goes to `NEEDS_CLARIFICATION`, which is still open — so without a feedback path it renders in the next prompt identically to a slot nobody has asked about yet. The agent asks the same question in the same words, gets the same answer, and the slot is `DEFERRED` after three rounds of a loop it cannot win. So the rejection reason is written to `SlotState.last_error` and carried into both halves of the next turn (`TurnPlan.clarifications`), which is why every message passed to `ValidationFailure` is phrased to be said out loud. From a live run:

> **user:** Gràcia would be perfect for me.
> **agent:** I hear you — Gràcia would be ideal. Unfortunately we don't have anything opening up there at the moment, but Poblenou and Sants are both pretty close by. Would either of those work as a second choice?

Three consequences follow from taking that seriously:

- **Bounds are loose on purpose.** A validator is a contract with the *model*, not with the employee. Its job is to catch a hallucinated year or a misheard number, not to argue with someone about their own plans — the only thing on the far side of a rejection is the same question again. `max_attempts_per_slot` is what stops the loop, not a tight bound.
- **A past date is a branch, not a rejection.** An employee who was due back last week and is still on the phone to an automated check-in is the most important call in the queue. `return_date` allows dates six months back so `return_delay_reason` can open on one, and the output distinguishes `overdue` (the date went by) from `delayed` (the date moved). Validation decides whether a value is *readable*; the branch decides what it *means*.
- **Some things can be checked but must not be rejected.** `validate_value` sees one value, so it cannot know that a return date is a fortnight away while clearance is still missing, or that the site someone picked is the one they already work at. Those are combinations, they live in `build_output`, and they produce a `review_flags` list rather than an objection — arguing with a caller about them mid-call would be both useless and rude.

Two things validation cannot do at all, and what is done instead:

- **A value can be the right shape and still be wrong.** A phone number missing a digit fails a length check; one with two digits transposed passes everything and is simply somebody else's number. `SlotDefinition.readback` marks those slots and the agent repeats the value back — which is what every real phone system does, for this reason.

  The flag is on `SlotState`, not just in the prompt, and that is the whole difference between it working and not. A prompt instruction alone lets the model read back whenever it likes, including on the turn that fills the last slot — which is also the turn the conversation ends, since the closing line is whatever the agent said. The bot asks "is that correct?" and hangs up, and because the readback slot is usually the last one asked, that is the likely path rather than a rare one. `SlotState.confirmed` makes an unconfirmed value keep the conversation open for one more turn regardless of how few slots are left. It lives on `SlotState` rather than `ConversationState` because that is what the `slots` JSONB column round-trips: the first version was correct in memory, lost on save, and completed on exactly the turn it was supposed to prevent.
- **Normalising makes the record and the transcript disagree.** "mornings if that's possible" is stored as `morning`. The `SLOT_FILLED` event carries both, so the admin's event log is the one place they can be compared.

### Two real UI adapters, one engine

- **`chat/`** — a server-rendered Django page, progressively enhanced with [HTMX](https://htmx.org/) (one vendored 50 KB file, no build step, no npm). The composer posts the same form to the same URL either way: with the `HX-Request` header the view returns just the conversation fragment and HTMX swaps it in place; without it (JavaScript off, or `curl`) the view falls back to POST → redirect → GET and the page still works end to end. The fragment is the same template the full page `{% include %}`s, so the two render paths cannot drift — `tests/chat/test_conversation_flow.py` asserts that directly. Idempotency: the form carries the `turn_index` it was rendered with, and a resubmission with a stale index is ignored. That guard is check-then-act, so the store is the real arbiter — `ConcurrentModificationError` is caught and re-rendered rather than surfacing as a 500.
- **`voice/`** — a [pipecat](https://github.com/pipecat-ai/pipecat) pipeline, one OS process per call: WebRTC transport → Silero VAD → Deepgram STT → `UserTurnProcessor` → **`ConversationEngineProcessor`** → ElevenLabs TTS → transport.

The interesting stage is the third one. A stock pipecat bot puts an *LLM service* there, and that LLM decides what to say next. Here the slot engine occupies that position instead, so pipecat owns the media — transport, VAD, turn detection, interruptions, STT, TTS — and owns none of the conversation. Which slot is still open, what counts as an answer, when the conversation ends and what the structured output looks like are all decided by the same `TurnEngine` the text adapter drives, against the same Postgres row. No workflow logic is duplicated between the two surfaces, and a conversation started in chat can be continued by voice with `--conversation-id`.

Deepgram and ElevenLabs are reached through pipecat's own service classes rather than an in-house `VoiceProvider` interface. Pipecat *is* the vendor abstraction here — swapping either is a one-line change — and writing another interface on top would be an abstraction with exactly one implementation.

### Why not `pipecat-flows`

Pipecat ships a node-graph conversation framework (`pipecat.flows`), a genuine alternative to the slot machine and better at some things: each node exposes the LLM one task and only the tools it needs, which measurably helps weaker models. It is not used here, because this workflow is a checklist with branches rather than a gated sequence — nothing in it determines whether the next question is even legal. Three things decide it:

1. **Revision.** The engine accepts a new value for an already-answered slot, so "actually, push my return to the 15th" just re-fills `return_date` four turns later. A node graph needs either a global revise-anything tool at every node — reintroducing the wide prompt node graphs exist to avoid — or edges from every node back to every other node.
2. **Multi-fact answers.** "Yes I'm all set, coming back on the 1st of September" fills two slots in one utterance. A node graph takes one and re-asks the other, which sounds robotic in voice.
3. **Durability.** Flows keeps conversation state in `flow_manager.state`, an in-process dict. `ConversationState` is written to Postgres after every turn, so a bot dying mid-call loses the audio session, not the conversation.

A node graph would be the better choice for a genuinely gated script — insurance underwriting, medical triage — where step N decides whether step N+1 may happen at all.

## Voice path

```bash
pip install -r requirements.txt          # pulls in pipecat + Deepgram/ElevenLabs
# add to .env:  DEEPGRAM_API_KEY=...  and  ELEVENLABS_API_KEY=...

python -m voice.preflight                # verify keys before dialling
./run.sh                                 # then click "Voice" on the landing page
```

`voice.preflight` checks Postgres, OpenRouter, Deepgram and ElevenLabs, and reports the ElevenLabs subscription tier and whether the configured voice exists in the account. It's worth running first: the failure modes inside a live WebRTC session are hard to read — a rejected key and a voice id that isn't in your account both present as "the bot never says anything", with nothing useful in the logs.

A call is a page in the app (`/chat/<id>/voice/`), not a separate tool: press **Start call**, allow the microphone, and talk. The bot speaks the same greeting the chat page renders, then runs the conversation. Transcript, event log and structured output land in Postgres exactly as they do for text.

The browser side is plain `RTCPeerConnection` — no client SDK and no bundler, the same choice as the vendored htmx. Signalling is a single POST to `/api/offer`, because the offer is sent after ICE gathering completes rather than trickling candidates; that needs no second endpoint and buys nothing when the bot is on the same host.

**The transcript panel beside the call reads Postgres, not the audio pipeline.** It polls `/chat/<id>/transcript.json` once a second. Every turn is persisted by `ConversationRunner` before the agent finishes speaking it, so the database is a complete and current view of a live call — no RTVI plumbing, and the same panel works for both surfaces. Open a voice call on a conversation you started by typing and its history is already there.

`python -m voice.bot --conversation-id <uuid>` runs the same call against pipecat's playground instead, which is worth keeping for debugging: it exposes the raw frame and metrics view that a product UI has no business showing.

**No ngrok, no public URL, no webhook — locally.** The pipeline runs in-process, so there is nothing to tunnel and no inbound endpoint to secure. The alternative — renting the media session from a hosted agent product and serving it a `/v1/chat/completions`-shaped webhook — needs localhost exposed to the public internet, a shared secret on that endpoint, and some way to correlate an inbound call with a conversation id. Owning the pipeline removes all three. Worth saying plainly, though: this advantage is specific to a browser calling a server on the same machine. On telephony — which is how these employees would really be reached — the carrier has to reach the app, so a public webhook and signature verification come back. See "Description of potential improvements".

**What that costs:** owning the media session makes the scaling unit a process per concurrent call rather than a worker per request — see "Scaling". Renting it is cheaper on that axis. The trade buys direct control over barge-in, VAD and turn detection, which is where a voice agent actually feels good or bad.

**A note on nltk.** pipecat imports nltk for sentence splitting, and nltk ships a CWE-427 guard that blocks any module resolving *underneath the current working directory*. With the virtualenv inside the repo (`.venv/`) that describes every installed package, so importing pipecat from the project root fails outright — and `PYTHONSAFEPATH=1`, which the error message suggests, does not help, because the check is on where the module resolves rather than on `sys.path`. `voice/__init__.py` detects exactly that misdetection (site-packages resolving under the CWD) and disables the guard only then; with a venv outside the repo, or under Docker, it stays fully active. Creating the virtualenv outside the project avoids the situation entirely.

**Turn-taking** is the subtlest part of the voice path.

Deepgram finalises a transcript whenever its endpointing threshold is met, so one sentence containing a natural pause ("I'll be back on… the 15th") arrives as two or three `TranscriptionFrame`s. Running a turn per frame would queue several turns for a single utterance and answer stale fragments seconds later, over whatever the user is saying by then. So `ConversationEngineProcessor` accumulates transcripts and runs a turn only on an end-of-turn signal.

That signal is `UserStoppedSpeakingFrame`, and it comes from `UserTurnProcessor` — not from the transport, which only produces VAD-level frames. A pipeline missing that stage transcribes and never replies, silently, so `tests/voice/test_pipeline_wiring.py` asserts the pipeline is assembled to deliver it rather than trusting that it is. Its default stop strategy is a smart-turn model rather than a silence timer: it judges whether an utterance *sounds* finished, which is the right trade when someone is working out a date mid-sentence.

Because the processor waits on a signal it does not generate itself, `VOICE_TURN_FALLBACK_SECS` (default 4s) runs the turn anyway if no end-of-turn signal ever arrives — late is recoverable, mute is not. Barge-in cancels the in-flight turn rather than letting its reply keep streaming into TTS.

Knobs, in the order worth trying: `VOICE_VAD_STOP_SECS` (0.8s — silence before VAD calls the end of speech), then `VOICE_TURN_FALLBACK_SECS`, then Deepgram's `endpointing`.

## Scaling

Text and voice scale very differently, and the design is shaped around that.

**Text** scales like an ordinary web app. `TurnEngine.handle_turn` is a pure function — `ConversationState` in, `ConversationState` out — with no session and nothing surviving between requests, so any worker can serve any turn of any conversation. Concurrency is settled by the store: `save_turn` takes the row lock and rejects a `turn_index` that does not strictly advance, so a double-submitted turn cannot be applied twice and no sticky sessions are needed.

**Voice** does not. A call is a long-lived media session holding a WebRTC connection, a VAD model and open STT/TTS streams, so capacity is `concurrent calls × per-bot memory/CPU`, and the deployment shape is a bot-runner spawning a process (or container) per call. What keeps that affordable is that **the bot holds no conversation state of its own** — everything durable is written to Postgres at the end of every turn. Bots are disposable: a crashed bot loses the audio session, not the conversation, and the same `conversation_id` can be resumed by a new call or by the text chat.

Per turn the cost is two LLM calls (reply + extraction) plus one Deepgram and one ElevenLabs stream, of which only the reply is on the critical path.

**What ships here is the demo shape, not that one.** `app.py` runs the media for each call in the same event loop as the web server, which is right for one or two concurrent calls and wrong past that — a busy call competes with request handling. Splitting them is a deployment change rather than a code change: the call is `voice/session.py::run_call` either way, and `python -m voice.bot` is already the process-per-call version of exactly the same pipeline.

## Explanation of key design decisions

### What is built here, and what is rented

Pipecat, Deepgram and ElevenLabs are used deliberately and kept at arm's length. The dividing line is: **vendors own the media, this codebase owns the conversation.**

Rented, on purpose: WebRTC transport, VAD, turn detection, interruption handling, speech-to-text, text-to-speech. Writing any of those would be worse than the library and would prove nothing. Pipecat *is* the vendor abstraction — swapping Deepgram or ElevenLabs is a one-line change in `voice/pipeline.py` — so no in-house `VoiceProvider` interface wraps them.

Built here, and the reason the two are separable:

- **There is no LLM service in the pipeline.** A stock pipecat bot puts one where `ConversationEngineProcessor` sits, and that LLM decides what to say next. Here the slot engine occupies that stage instead. Everything that constitutes the product — which slot is open, what counts as an answer, when to clarify vs. defer vs. give up, when the conversation is finished, what the structured output contains — is in `engine/`, which imports nothing from pipecat, Django, or the workflow (`tests/engine/test_no_business_logic_leak.py` enforces that mechanically).
- **The conversation outlives any transport.** `TurnEngine.handle_turn` is a pure function and every turn is written to Postgres, so a conversation started in the chat page can be continued by voice with `--conversation-id`, and a bot that dies mid-call loses the audio session, not the conversation. Both surfaces go through one `ConversationRunner`, so "two adapters, one engine" is a code fact rather than a claim.
- **The framework's own conversation layer is deliberately unused.** `pipecat.flows` is the obvious path — see "Why not `pipecat-flows`" for the three behaviours (revision, multi-fact answers, durable state) that rule it out here, and the case where it *would* be the better choice.
- **The latency work is in the engine, not the pipeline.** A streamed reply running concurrently with a separate extraction call is what keeps ~3s of dead air off every voice turn — a measured decision about how the engine talks to the model, invisible to pipecat. Details below.

### Decisions

- **`employee_name` is seed context, not a slot.** This is proactive outreach — HR already knows who it's calling — so it's supplied at conversation start (`ConversationState.context`), never asked.
- **`return_status` and `manager_follow_up` are derived, not asked.** `return_status` (`scheduled`/`delayed`/`unknown`) comes from comparing the final `return_date` to an optional `expected_return_date` seeded in context — pass `?expected_return_date=YYYY-MM-DD` to `/chat/new/`, or `--expected-return-date` to `seed_demo_conversation`, then answer with a different date mid-conversation to see `"delayed"`. `manager_follow_up` is `True` if the employee requested a callback, **or** a yes/no slot resolved to the concerning answer (not cleared, needs accommodation), **or** a yes/no slot never got resolved at all (deferred/refused) — an unanswered question is treated as needing a human look, not swept into a default "no". See `workflows/employee_return/output.py`.
- **`requires_accommodation` and `medical_clearance` are `bool | None`, not `bool`.** `None` means the employee never gave a clear answer after retries (`SlotStatus.DEFERRED`/`REFUSED`) — deliberately distinct from an explicit "no". Coercing both to `False` via `bool(None)` would silently hide exactly the conversations HR most needs to see: a model failing to classify a clear "yes, I need accommodation" and deferring the slot after max retries reads, in the output JSON, as an employee who said no. Pinned by `tests/workflows/test_employee_return_branching.py::test_deferred_accommodation_is_unknown_not_a_false_no`.
- **Speaking and extracting are two LLM calls, run concurrently.** One forced tool call returning both the prose and the extraction is the obvious design, and it is a latency trap: forcing a tool call suppresses natural text, so nothing can be said until the entire JSON has been generated. Measured against the default model on a real transcript: **time-to-first-token ~1.0s for the reply, ~4.1s for the extraction** — serialising them costs roughly three seconds of dead air on every voice turn. `stream_reply` is the only thing on the critical path (audio starts on the first token) while `extract_slots` resolves alongside it and updates slot state for the *next* turn — see `engine/llm.py::LLMProvider` and `TurnEngine.handle_turn`. Extraction stays a forced tool call, which is affordable precisely because it is off the critical path; left optional, smaller models skip it entirely.
- **Both prompts state today's date.** A model has no way to know what day it is and anchors on its training data instead: asked on 2026-08-05, "the 1st of September" resolves to `2025-09-01` — a date in the past, which makes `return_status` meaningless. The prompts carry the current date and the rule that a bare month-and-day means the *next* occurrence, never one in the past. See `llm_providers/prompts.py::_today_block`.
- **A slot can be opened *and* filled in the same turn.** "No, and I'd rather not say why" answers `open_to_transfer` and refuses `decline_reason` — but `decline_reason` is `NOT_APPLICABLE` until the first answer lands, both inside one turn. Applying extractions in a single pass silently discarded the second half of what the user said, and the same bug dropped the detail from "yes, I can't stand for long periods". `apply_extractions` now runs to a fixpoint: apply what is applicable, re-run the branch predicates, repeat until a round changes nothing. Extractions for slots that are *permanently* closed are still dropped. This was found by adding the second workflow, and it had been latent in the first one the whole time.
- **The database enforces one message per role per turn.** `save_turn`'s `turn_index` guard already rejects a replay under a row lock, so `UniqueConstraint(conversation, turn_index, role)` never fires in normal operation. It exists because the store's guard is application-level: a migration, a backfill, or a second writer bypasses it, and "this can't happen" should be a property of the schema rather than a claim about today's callers.
- **Indexes are added per query, not per column.** Four exist, each backed by something the code actually runs — most importantly `ConversationMessage(conversation, created_at, id)`, whose field order matches `load_transcript`'s `order_by` exactly, because that query runs on every turn of every conversation on both surfaces. `sentiment` and `is_complete` are deliberately *not* indexed: two or three distinct values on a table always filtered by workflow first, where a single-column index costs write throughput and buys nothing.
- **A failed reply loses the turn; a failed extraction does not.** The user already heard an answer, so the slots simply don't advance and get asked again — see `TurnEngine.handle_turn`.
- **Already-answered slots are sent to the model too.** The engine accepts revisions to `FILLED`/`DEFERRED` slots, so the prompt carries them in a separate "already on file, only report if the user corrects it" block (`engine/schema.py::KnownSlot`). Without it the model has no way to know it should report the revision the engine is willing to accept, and the delayed-return-date scenario silently never fires. `tests/llm_providers/test_prompts.py` asserts on the prompt text for exactly that reason.
- **`SlotExtraction.value` is a required, concretely-typed union, not `Any`.** `Any` renders in the tool JSON schema as an unconstrained `{}`, and an optional field with `default: null` is the easiest thing in a schema for a model to skip — extractions then arrive as `resolution="answered"` with no value and are discarded, turning a clear "yes, I have clearance" into `NEEDS_CLARIFICATION` and eventually `DEFERRED`. The engine still handles that case defensively, but logs it as `answered_without_value` rather than conflating it with a genuinely ambiguous user.
- **Finalization never fails the conversation.** Every output field except `conversation_summary`/`sentiment` is built from already-validated slot state, so an `LLMFailure` on the final call degrades only the prose: the structured output is still written, a `FINAL_SYNTHESIS_FAILED` event is recorded, and an empty summary marks it re-runnable. Letting it raise would strand the conversation permanently — the turn marking it complete has already committed, so there would be no output and no retry path.
- **The engine and persistence store are async.** A live voice pipeline drives the engine from inside an event loop, where a synchronous vendor SDK blocks audio input and TTS, and where Django refuses synchronous ORM calls outright. The Django adapter wraps its own sync bodies with `sync_to_async`; the views stay sync and bridge with `async_to_sync`. Timeouts are explicit (`LLM_TIMEOUT_SECONDS`) rather than inherited from the SDK's 600s default.
- **`PersistenceStore` is a deliberately narrow Protocol**, not a generic repository over Django's ORM (which is already an abstraction). It exists so the engine can run with zero DB using `InMemoryPersistenceStore`, and so the thread-hopping needed to touch the ORM from an event loop stays inside the Django adapter — a generic CRUD layer wouldn't earn its keep.
- **No `VoiceProvider` interface exists.** Pipecat's `DeepgramSTTService` / `ElevenLabsTTSService` already are that abstraction, and swapping either is a one-line change in `voice/pipeline.py`. A second interface wrapping them would have exactly one implementation.
- **LLM provider is OpenRouter**, not a single vendor, specifically so the model is a config change (`OPENROUTER_MODEL`), not a code change — the real payoff of "LLM provider abstraction," not just an unused seam. That payoff is not hypothetical; it is the single highest-impact change made to this project, and it was one line. Six tool-calling models were run against an identical transcript and the real prompts, measuring time-to-first-token (what a caller waits before hearing anything), extraction latency (what a chat user waits, because a turn is persisted only once extraction resolves) and extraction accuracy:

  | model | TTFT (median) | extraction (median) | extraction (max) | slots correct |
  |---|---|---|---|---|
  | `anthropic/claude-haiku-4.5` | **0.91s** | **1.78s** | 2.05s | 9/9 |
  | `deepseek/deepseek-v4-flash` | 3.63s | 35.05s | 37.08s | 9/9 |
  | `google/gemini-3.6-flash` | — | — | — | *malformed tool call* |
  | `google/gemini-3.5-flash-lite` | — | — | — | *malformed tool call* |
  | `openai/gpt-oss-120b` | — | — | — | *malformed tool call* |
  | `qwen/qwen3.7-flash` | — | — | — | *provider error* |

  Same prompts, same transcript, same code: 4× on time-to-first-token and roughly 20× on extraction, for a change to one environment variable. Three of the six could not produce a valid extraction against the tool schema at all, which is the concrete argument for `SlotExtraction.value` being a typed, required field rather than `Any` — models differ enormously in how carefully they fill a schema, and the strict one fails loudly instead of returning something that looks fine and isn't. This is a small sample on one transcript and it is not an eval harness; see "Description of potential improvements" for the version that would actually rank models.
- **Slot order comes from the workflow definition, never from `state.slots`.** `ConversationState.slots` is a plain dict, and Postgres **JSONB does not preserve object key insertion order** — it reorders keys internally. Inferring "which slot to ask about next" from dict order passes every engine-level test (they use an in-memory store) and then breaks silently once conversations round-trip through Postgres. Order is always derived from `WorkflowDefinition.slots`, which is stable Python source order — see `TurnEngine._open_slots_in_declared_order` and the regression test `test_open_slots_are_ordered_by_workflow_declaration_not_dict_order`.

## Testing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# 145 tests. No DB, no network, no API key, no audio devices.
pytest

# All 176, including the two suites that need a real Postgres.
docker compose up -d db
DJANGO_SETTINGS_MODULE=config.settings POSTGRES_HOST=localhost POSTGRES_PORT=5432 \
  pytest
```

`pytest` on its own runs everything that doesn't need a database, and prints which suites it skipped and why. That split is deliberate: the engine, the workflows and the providers have no Django dependency, and `DJANGO_SETTINGS_MODULE` is left unset in `pyproject.toml` so that stays true by construction rather than by convention — if something under `engine/` ever grows a Django import, the bare run fails. `tests/persistence_django` and `tests/chat` are the two suites that legitimately need it, and `tests/conftest.py` skips them rather than letting a collection error abort the run.

No test makes a network call and none needs an API key: providers are injected directly (`tests/support/fake_llm.py`), and the OpenRouter adapter is tested against a mocked SDK boundary.

Coverage highlights: the PRD's required conversation scenarios — happy path, delayed return, not medically cleared, refusal, topic change, ambiguous/incomplete answer, and simulated LLM failure (`tests/workflows/test_employee_return_branching.py`); an import-graph test enforcing the engine/business-logic boundary mechanically; a database concurrency test proving a double-submitted turn can't be applied twice, plus adapter-level tests proving that rejection surfaces as a re-render rather than a 500; and an end-to-end test proving `expected_return_date` is reachable through the real `/chat/new/` entry point.

Validation gets two suites, because the validators and the feedback path are one feature and fail as one. `tests/workflows/test_validators.py` covers each helper in isolation, including the rejection *messages* — they are read aloud by the agent, so a message that only makes sense to a programmer is a bug. `tests/engine/test_validation_feedback.py` covers the round trip, and its last test is the one that matters: it asserts on what the model was actually handed, not on engine state. A scripted fake returns whatever it was scripted with regardless of what it was asked, which is precisely how a slot could be re-asked identically three times behind a green suite.

`tests/workflows/test_internal_mobility.py` runs the second workflow through the unchanged engine — branch predicates opening in both directions, a two-level branch chain, a decline reversed four turns later, and an output derivation with nothing in common with the first workflow's. `tests/engine/` covers the cascade it exposed: a slot opened by one extraction being filled by another in the same turn, in either extraction order.

`tests/chat/` covers both render paths — that an HTMX turn returns the same conversation markup a reload would, and that consecutive HTMX turns keep advancing `turn_index` rather than silently hitting the stale-index guard.

`tests/voice/` drives `ConversationEngineProcessor` with real pipecat frames against the in-memory store — no microphone, no Deepgram, no ElevenLabs, no Postgres. It asserts the things that would break a live call: that a reply arrives as several `TextFrame`s rather than one (so TTS can start on the first sentence), that the turn is persisted through the same `ConversationRunner` the text adapter uses, and that neither a lost write race nor an unexpected exception is allowed to escape and kill the media session.

**On the limits of fakes.** A scripted fake returns its script regardless of what it was asked, so it cannot catch a prompt that fails to *ask* for something — revision reporting, the typed `value` field and date grounding all sit in that blind spot. Those are covered by tests that assert on the prompt text and the tool schema directly rather than on fake-driven behaviour.

## Description of potential improvements

Deferred deliberately, each for a stated reason rather than by omission:

- **An eval harness over the workflows.** The most valuable missing piece, and the honest answer to "which model should this run on." Model choice is currently a config value picked by judgement; it should be picked by measurement. The substrate already exists — `ConversationEvent` records every slot transition, so a run is scoreable without a human reading transcripts. The shape: a set of fixed transcripts per workflow (the same scenarios the branching tests cover — clean answers, multi-slot answers, revisions, refusals, ambiguity), replayed against each candidate model N times, scored on slot-level extraction accuracy, `answered_without_value` rate, `LLMFailure` rate, turns-to-completion, and cost/latency per conversation. That turns `OPENROUTER_MODEL` from a guess into a ranked decision, catches prompt regressions that unit tests structurally cannot, and is the only way to know whether a cheap fast model is *good enough* for the voice path — where latency matters most and a large model costs the most. It also generalises: every workflow added to the platform gets scored by the same harness.
- **A typed context model per workflow.** The clearest remaining rough edge, and the one the second workflow exposed. `ConversationState.context` is an untyped dict validated by nothing, yet it feeds the opening message — so a missing `employee_name` is a `KeyError` at conversation start rather than a validation error at seed time. Worse, four places now encode per-workflow knowledge of what belongs in it: `SEED_CONTEXT_PARAMS` and `DEMO_SEEDS` in `chat/views.py`, and an `if workflow.name == ...` in both `seed_demo_conversation` and `voice/bot.py`. A `context_model: type[BaseModel]` on `WorkflowDefinition` would fix all of it at once — seed entry points could build context generically by introspecting the model's fields, bad input would fail loudly at the boundary, and adding a workflow would stop requiring edits in four unrelated files. Deferred because it changes a platform type and the current version is honest about its limits, not because it's hard.
- **Language detection that does not cost a turn on voice.** Switching works on both surfaces, but the mechanisms are not equally sharp. Extraction runs concurrently with the streaming reply, so the *stored* language lands one turn late; the reply itself is already correct because the prompt tells the model to follow the user, which hides the lag on text. On voice there is a second, real gap: Deepgram in `multi` mode transcribes both languages but the engine only learns of a switch through the extraction call, so a caller who switches gets one turn where speech-to-text is right and the persisted state is stale. Deepgram returns a detected language per utterance; feeding that straight into `context` would close it without waiting for the model. Deferred because the current behaviour is correct, just one turn slower than it needs to be.
- **A validator that can see the rest of the conversation.** `validate_value` takes one value, so checks spanning two slots — a return date a fortnight out with clearance still missing, a preferred site that is the one the employee already works at — currently land in `build_output` as `review_flags`. That is the right *behaviour* (flag, don't reject: none of these are the employee being wrong) but the wrong *place*, since it means the check runs once at the end rather than as soon as the contradiction exists. An optional `validate_against_state` hook on `SlotDefinition` would let a workflow raise the flag on the turn it becomes true, and let the agent mention it while the person is still on the phone. Deferred because it changes a platform type for a gain that is real but small.
- **The site list should come from data, not a module constant.** `workflows/internal_mobility/sites.py` hardcodes four Barcelona sites, which is fine for a fixed demo and wrong for a company that opens a fifth. It wants to be a table, with `one_of` built from a query at conversation start rather than at import — which is the same argument as the typed context model above, arriving from a different direction.
- **A third workflow with a different shape.** The two that exist are both "ask a person some questions and record the answers." Something genuinely different — a workflow where an earlier answer determines whether a later question is *legal* rather than merely relevant — would be the real test of whether the slot machine generalises, and is the case where the README's own argument says a node graph would win.
- **Streaming the reply into the chat page.** The seam already exists: `ConversationRunner.advance` takes an `on_reply_chunk` callback, which voice uses to push tokens into TTS. Chat passes `None` and waits for the finished text. Wiring it to SSE would show text arriving word by word instead of a typing indicator — presentation work on an interface that is already there.
- **Retention, deletion and access control.** The largest deliberate gap, and the one most specific to this domain: this system stores medical clearance status against named employees, which is **GDPR Article 9 special-category data**. Three things are missing. (1) `/chat/<uuid>/` is unauthenticated — an unguessable URL is not access control, and production needs signed short-lived links for employees and SSO with role-based access for HR. (2) Nothing expires. The structured record plausibly lives as long as the employment relationship, but the *transcript* — where free-text disclosure actually lands — should not; the shape is an `expires_at` column plus a job that redacts transcripts and free-text slot values while keeping the aggregate record, and a `redacted_at` marker so removal is visible rather than indistinguishable from never having collected it. (3) Transcripts reach OpenRouter and audio reaches Deepgram/ElevenLabs, each a processor needing a DPA and a no-retention setting — a procurement decision as much as a technical one, and harder because OpenRouter routes across upstream providers. None of this is hard to build; all of it needs decisions from a customer's legal team rather than from a take-home.
- **More languages.** English and Spanish work end to end. Each additional language is one `opening_messages` entry per workflow plus a Deepgram code, but should not be claimed without listening to a native speaker use it — TTS prosody and STT accuracy vary by language and by voice, and neither is visible from a test suite.
- **RAG over HR policy documents** — this workflow's slots don't need a knowledge base; adding one would be an unused abstraction for this specific workflow.
- **Analytics dashboard** — the event log (already core, and browsable in Django Admin) is the substrate a dashboard would read from; the dashboard itself is separate presentation work.
- **A bot-runner service for voice.** `voice/bot.py` is one process serving one call, which is the right unit but not yet an orchestrator. Production needs something that accepts an inbound call, spawns a bot, and reports capacity — see "Scaling". The engine needs no changes for it; bots are already stateless.
- **Telephony, which is what this would actually run on.** The browser is a demo surface. Frontline employees on extended leave are reached by phone, not by being sent a link, so the production transport is a carrier — pipecat already ships serializers for Twilio, Telnyx, Plivo, Exotel, Vonage and Genesys, and the swap is in `voice/session.py` alone. Worth being precise about what changes, because it is not simply "more of the same":

  - **Most of WebRTC's difficulty disappears.** Twilio delivers audio as a plain WebSocket of 8kHz μ-law; there is no peer connection, no SDP, no ICE, and no NAT to traverse, because the phone network already solved reaching a handset. The per-call CPU cost drops with it, since aiortc's SRTP/Opus/jitter-buffer work is replaced by a μ-law lookup table. (WhatsApp is the exception — its calling API *is* WebRTC, and pipecat's `whatsapp` transport is built on the same `SmallWebRTCConnection` used here.)
  - **Narrowband audio is the real cost, and it needs measuring.** 8kHz band-limited audio through a carrier codec is materially harder to transcribe than a laptop microphone at 16kHz+, and this system is already sensitive to that: a misheard word leaves a slot `OPEN` and costs a turn. Deepgram publishes phone-tuned models, and choosing between them is an evaluation rather than a preference — the same argument the model table above makes, run again on telephony-band audio with recorded calls rather than clean speech. Expect the current STT settings (`endpointing`, `utterance_end_ms`) and `VOICE_VAD_STOP_SECS` to need retuning too, since silence and turn-taking sound different down a phone line.
  - **Outbound dialling is its own discipline.** Answering-machine detection, voicemail-versus-hang-up, no-answer retry policy, permitted calling hours per jurisdiction, and caller-ID reputation — people do not answer unknown numbers, which is a product problem before it is an engineering one. DTMF ("press 1 to confirm") also becomes an input channel the slot machine has no concept of.
  - **It reintroduces a public endpoint.** The carrier has to reach the app, so the "nothing to tunnel, nothing inbound to secure" property below is specific to the local demo: production needs a public webhook, request signature verification, and a way to correlate an inbound call with a `conversation_id`.
- **Feeding a genuinely interrupted utterance forward.** Half of this is now handled: a turn cancelled *before the agent has spoken* returns its words to the buffer, because the caller was pausing mid-sentence rather than interrupting anything (see `ConversationEngineProcessor._cancel_in_flight_turn`). The remaining case is real barge-in — the caller talks over a reply they have already started hearing. That utterance is still discarded on the assumption they are redirecting, which is usually right and sometimes loses a qualifier. Feeding it forward as context would be better but needs care, since the turn may have been cancelled either side of `save_turn`.
