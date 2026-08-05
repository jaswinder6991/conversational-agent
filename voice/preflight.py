"""Check the voice credentials before trying a live call.

    python -m voice.preflight

Verifies each key against the vendor's API and reports what it finds. This
exists because the failure modes inside a live WebRTC session are miserable to
diagnose — a rejected key, or a voice id that isn't in your account, both present
as "the bot just doesn't say anything", with nothing useful in the logs.
"""

from __future__ import annotations

import asyncio
import os
import sys

import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
django.setup()

import httpx  # noqa: E402
from django.conf import settings  # noqa: E402

OK, BAD, WARN = "  ok  ", " FAIL ", " warn "


def _line(status: str, label: str, detail: str = "") -> None:
    print(f"[{status}] {label}" + (f" — {detail}" if detail else ""))


async def check_deepgram() -> bool:
    if not settings.DEEPGRAM_API_KEY:
        _line(BAD, "Deepgram", "DEEPGRAM_API_KEY is not set")
        return False
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(
                "https://api.deepgram.com/v1/projects",
                headers={"Authorization": f"Token {settings.DEEPGRAM_API_KEY}"},
            )
    except Exception as exc:
        _line(BAD, "Deepgram", f"could not reach the API: {exc}")
        return False

    if response.status_code == 401:
        _line(BAD, "Deepgram", "key rejected (401)")
        return False
    if response.status_code != 200:
        _line(BAD, "Deepgram", f"unexpected status {response.status_code}: {response.text[:120]}")
        return False

    projects = response.json().get("projects", [])
    names = ", ".join(p.get("name", "?") for p in projects) or "no projects"
    _line(OK, "Deepgram", f"key valid ({names}); model={settings.DEEPGRAM_MODEL}")
    return True


async def check_elevenlabs() -> bool:
    if not settings.ELEVENLABS_API_KEY:
        _line(BAD, "ElevenLabs", "ELEVENLABS_API_KEY is not set")
        return False

    headers = {"xi-api-key": settings.ELEVENLABS_API_KEY}
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            user = await client.get("https://api.elevenlabs.io/v1/user", headers=headers)
            voices = await client.get("https://api.elevenlabs.io/v1/voices", headers=headers)
    except Exception as exc:
        _line(BAD, "ElevenLabs", f"could not reach the API: {exc}")
        return False

    if user.status_code == 401:
        _line(BAD, "ElevenLabs", "key rejected (401) — check it has text_to_speech permission")
        return False
    if user.status_code != 200:
        _line(BAD, "ElevenLabs", f"unexpected status {user.status_code}: {user.text[:120]}")
        return False

    tier = (user.json().get("subscription") or {}).get("tier", "unknown")
    _line(OK, "ElevenLabs", f"key valid; tier={tier}; model={settings.ELEVENLABS_MODEL}")

    # Streaming does work on the free tier (verified), so this is a heads-up
    # rather than a blocker: free plans cap concurrent requests and characters,
    # which shows up as choppy or truncated speech under load rather than as an
    # outright failure.
    if str(tier).lower() in ("free", "starter_free", ""):
        _line(
            WARN,
            "ElevenLabs tier",
            "free plan — streaming works, but concurrency and character caps are "
            "low; upgrade if speech is choppy or cuts out under load",
        )

    if voices.status_code == 200:
        available = {v["voice_id"]: v.get("name", "?") for v in voices.json().get("voices", [])}
        wanted = settings.ELEVENLABS_VOICE_ID
        if wanted in available:
            _line(OK, "ElevenLabs voice", f"{available[wanted]} ({wanted})")
        else:
            # Voice IDs are per-account. The shipped default is only a
            # suggestion, so print real choices rather than just complaining.
            _line(
                BAD,
                "ElevenLabs voice",
                f"{wanted} is not in this account — TTS will fail. "
                f"Set ELEVENLABS_VOICE_ID in .env to one of the {len(available)} below:",
            )
            for voice_id, name in list(available.items())[:8]:
                print(f"           {name:<24} {voice_id}")
            return False
    return True


async def check_openrouter() -> bool:
    if not settings.OPENROUTER_API_KEY:
        _line(BAD, "OpenRouter", "OPENROUTER_API_KEY is not set")
        return False
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.OPENROUTER_API_KEY}"},
                json={
                    "model": settings.OPENROUTER_MODEL,
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "max_tokens": 5,
                },
            )
    except Exception as exc:
        _line(BAD, "OpenRouter", f"could not reach the API: {exc}")
        return False

    if response.status_code != 200:
        _line(BAD, "OpenRouter", f"{response.status_code}: {response.text[:160]}")
        return False
    _line(OK, "OpenRouter", f"model {settings.OPENROUTER_MODEL} responded")
    return True


async def check_database() -> bool:
    from asgiref.sync import sync_to_async
    from django.db import connection

    @sync_to_async(thread_sensitive=True)
    def _ping() -> str:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            cursor.fetchone()
        return connection.settings_dict["HOST"]

    host = settings.DATABASES["default"]["HOST"]
    try:
        await _ping()
    except Exception as exc:
        # psycopg's message is several lines of per-address detail; the first
        # line is the only part worth showing, and the fix is almost always one
        # of two things.
        summary = str(exc).strip().splitlines()[0]
        _line(BAD, "Postgres", f"{host}:{settings.DATABASES['default']['PORT']} — {summary}")
        if host == "db":
            print("           'db' is the docker-compose service name and only resolves inside")
            print("           the web container. Set POSTGRES_HOST=localhost in .env — compose")
            print("           overrides it back to 'db' for its own container.")
        else:
            print("           Is it running?  docker compose up -d db")
        return False
    _line(OK, "Postgres", f"reachable at {host}")
    return True


async def main() -> int:
    print("Voice preflight\n")
    results = [
        await check_database(),
        await check_openrouter(),
        await check_deepgram(),
        await check_elevenlabs(),
    ]
    print()
    if all(results):
        print("All good. Start a call with:")
        print("  python -m voice.bot --employee-name David --expected-return-date 2026-09-01")
        return 0
    print("Fix the FAIL lines above, then re-run.")
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
