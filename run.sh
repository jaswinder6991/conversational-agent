#!/usr/bin/env bash
#
# One command to get the system running:
#
#     ./run.sh
#
# Starts Postgres, applies migrations, and serves the app. Everything else —
# both workflows, both languages, text and voice, the admin — is linked from
# the landing page it prints.
#
# Voice runs in this same process: a call is a long-lived task on the server's
# event loop, which is what the uvicorn note at the bottom is about.
# `python -m voice.bot --conversation-id <uuid>` is the separate,
# process-per-call version — pipecat's playground, for debugging a call frame
# by frame.

set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8000}"
PYTHON="${PYTHON:-.venv/bin/python}"

die() { printf '\n  %s\n\n' "$*" >&2; exit 1; }
step() { printf '\033[2m%s\033[0m\n' "$*"; }

[ -x "$PYTHON" ] || die "no interpreter at $PYTHON — create one with:
    python -m venv .venv && .venv/bin/pip install -r requirements.txt"

[ -f .env ] || die "no .env — copy the template and add your keys:
    cp .env.example .env"

if lsof -ti:"$PORT" >/dev/null 2>&1; then
  die "port $PORT is already in use. Stop the other server, or:
    lsof -ti:$PORT | xargs kill -9"
fi

# Note this checks the *engine*, not the app. Docker Desktop's window can be
# open with the engine stopped — the socket file is left behind, so it looks
# fine right up until something tries to use it.
docker info >/dev/null 2>&1 || die "can't reach the Docker engine.
Docker Desktop's window being open isn't enough — check the status indicator
says 'Engine running', or quit and reopen it. Then try again.
(Or point POSTGRES_HOST/POSTGRES_PORT at a Postgres you're running yourself.)"

step "› starting postgres"
docker compose up -d db >/dev/null

# `docker compose up -d` returns as soon as the container is created, which is
# well before Postgres accepts connections — migrating immediately loses the
# race. The healthcheck in docker-compose.yml is the thing that actually knows.
step "› waiting for it to accept connections"
for _ in $(seq 1 30); do
  status="$(docker compose ps db --format '{{.Health}}' 2>/dev/null || echo '')"
  [ "$status" = "healthy" ] && break
  sleep 1
done
[ "${status:-}" = "healthy" ] || die "postgres did not become healthy. Check: docker compose logs db"

step "› applying migrations"
export DJANGO_SETTINGS_MODULE=config.settings
export POSTGRES_HOST="${POSTGRES_HOST:-localhost}"
export POSTGRES_PORT="${POSTGRES_PORT:-5432}"
"$PYTHON" manage.py migrate --no-input >/dev/null

cat <<BANNER

  Employee Return Coordinator

    http://localhost:$PORT/          everything starts here
    http://localhost:$PORT/admin/    transcripts, slot events, structured output

  Chat and voice both run from this one process. Ctrl-C to stop.
  Postgres keeps running — 'docker compose down' stops it.

BANNER

# uvicorn rather than `manage.py runserver`: a voice call is a long-lived task
# on the server's event loop, and runserver gives each request a throwaway
# loop (see config/asgi.py).
exec "$PYTHON" -m uvicorn config.asgi:application --host 0.0.0.0 --port "$PORT" --reload
