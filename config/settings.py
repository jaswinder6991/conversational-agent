"""Django settings for the Employee Return Coordinator project."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "django-insecure-dev-key-change-me")
DEBUG = os.environ.get("DJANGO_DEBUG", "true").lower() == "true"
ALLOWED_HOSTS = [h.strip() for h in os.environ.get("DJANGO_ALLOWED_HOSTS", "*").split(",") if h.strip()]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "persistence_django",
    "knowledge_pgvector",
    "chat",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"

# Database — Postgres via discrete env vars (docker-compose sets these; local
# dev without Docker can point POSTGRES_HOST at localhost). No DATABASE_URL
# parsing dependency needed for a handful of well-known vars.
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.environ.get("POSTGRES_DB", "employee_return"),
        "USER": os.environ.get("POSTGRES_USER", "employee_return"),
        "PASSWORD": os.environ.get("POSTGRES_PASSWORD", "employee_return"),
        "HOST": os.environ.get("POSTGRES_HOST", "db"),
        "PORT": os.environ.get("POSTGRES_PORT", "5432"),
    }
}

# Two independent knobs on how the app uses database connections. Both default
# off, so the shipped behaviour is unchanged and a load test can measure one
# against the other by flipping an environment variable rather than editing
# code. They are designed to be turned on together — see persistence_django/db.py.
#
# DB_RELEASE_DURING_LLM closes the connection at the end of each database
# operation instead of at the end of the request, so the ~4s a turn spends
# waiting on OpenRouter costs no connection. On its own it trades one connect
# per request for about four.
#
# DB_POOL_MAX_SIZE is what makes those extra opens free: psycopg's pool hands
# back an established connection instead of a new handshake. Postgres then sees
# at most this many connections no matter how many requests are in flight.
DB_RELEASE_DURING_LLM = os.environ.get("DB_RELEASE_DURING_LLM", "false").lower() == "true"
DB_POOL_MAX_SIZE = int(os.environ.get("DB_POOL_MAX_SIZE", "0"))
if DB_POOL_MAX_SIZE:
    # Django refuses pooling together with persistent connections, so
    # CONN_MAX_AGE must stay at its default 0.
    DATABASES["default"]["OPTIONS"] = {
        "pool": {"min_size": 2, "max_size": DB_POOL_MAX_SIZE, "timeout": 10},
    }

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# --- Application-specific settings ------------------------------------------

# 'openrouter' is the only supported value — there is no keyless mode. The seam
# exists so a second provider is a config change; an unknown value fails loudly
# at startup rather than silently degrading. Deterministic fakes live only in
# the test suite (tests/support/fake_llm.py), never behind this setting.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openrouter")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
# The two calls in a turn have different requirements, so each runs on its own
# model. The reply is streamed into a live conversation — latency-critical,
# low-stakes — so it defaults to a fast model. Extraction (and the final
# synthesis) is off the critical path and is where a mistake corrupts the
# record, so it defaults to a stronger one. An explicitly-set OPENROUTER_MODEL
# applies to both, for a single-model deployment; the per-call variables win
# over everything.
_OPENROUTER_BASE_MODEL = os.environ.get("OPENROUTER_MODEL")
OPENROUTER_REPLY_MODEL = (
    os.environ.get("OPENROUTER_REPLY_MODEL")
    or _OPENROUTER_BASE_MODEL
    or "anthropic/claude-haiku-4.5"
)
OPENROUTER_EXTRACTION_MODEL = (
    os.environ.get("OPENROUTER_EXTRACTION_MODEL")
    or _OPENROUTER_BASE_MODEL
    or "anthropic/claude-sonnet-5"
)
# Lower this for the voice path — the call sits inside a live session.
LLM_TIMEOUT_SECONDS = float(os.environ.get("LLM_TIMEOUT_SECONDS", "30"))

# Knowledge base (RAG). Entirely optional: with an unseeded table retrieval
# returns nothing and the agent answers exactly as it did before. Seed it with
# `manage.py seed_policy_kb`.
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "openai/text-embedding-3-small")
# Cosine similarity a passage must clear to reach the prompt. Measured, not
# guessed: against the seeded corpus, off-topic questions ("what shift?", "can
# we switch to Spanish?") peak at 0.27 while on-topic ones run 0.29–0.63, so
# 0.30 sits in the gap with a little room above the noise. The prompt is the
# second filter — it tells the model to decline rather than stretch a weak
# extract — which is why a slightly permissive floor beats a strict one.
KNOWLEDGE_MIN_SCORE = float(os.environ.get("KNOWLEDGE_MIN_SCORE", "0.30"))

# Voice (pipecat). Only needed to run voice/bot.py — the text path needs none
# of these, and no Django view reads them.
DEEPGRAM_API_KEY = os.environ.get("DEEPGRAM_API_KEY", "")
DEEPGRAM_MODEL = os.environ.get("DEEPGRAM_MODEL", "nova-3")
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
# Voice ids are per-account; `python -m voice.preflight` lists what yours has.
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "hpp4J3VqNfWAUOO0d1Us")
# flash models trade a little quality for latency, which is the right trade
# inside a live call.
ELEVENLABS_MODEL = os.environ.get("ELEVENLABS_MODEL", "eleven_flash_v2_5")

# 'multi' (default) or 'fixed'. See voice/pipeline.py::MULTILINGUAL — 'multi'
# is what lets a caller switch language mid-call; 'fixed' pins speech-to-text
# to the language the conversation started in.
DEEPGRAM_LANGUAGE_MODE = os.environ.get("DEEPGRAM_LANGUAGE_MODE", "multi")
# Silence (seconds) before VAD calls the end of a turn. Silero's own default is
# 0.2, which cuts people off mid-sentence when they pause to work out a date.
VOICE_VAD_STOP_SECS = float(os.environ.get("VOICE_VAD_STOP_SECS", "0.8"))
# Safety net: run a turn anyway if this long passes with a buffered transcript
# and no end-of-turn signal. Guards against the bot going silent entirely.
VOICE_TURN_FALLBACK_SECS = float(os.environ.get("VOICE_TURN_FALLBACK_SECS", "4.0"))
