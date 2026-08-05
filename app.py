"""The application: Django and the voice signalling endpoint, one process.

    uvicorn app:application

Chat, the admin and the voice UI are all served from a single port, and a voice
call is started from a button in that UI rather than a command in a second
terminal. `/api/offer` is FastAPI because pipecat's WebRTC pieces are built on
it; everything else is Django, mounted underneath.

**This is a demo-shaped deployment, deliberately.** aiortc runs the media for
each call in this same event loop, so concurrent calls compete with request
handling — fine for one or two, wrong past that. The README's "Scaling" section
describes the real shape (a process per call, which is what `voice/bot.py`
still is). Splitting them is a deployment change, not a code change: the call
itself is `voice/session.py::run_call` either way.
"""

from __future__ import annotations

import os

import django
from fastapi import FastAPI

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

# Importing the package installs the nltk import-guard workaround pipecat needs.
import voice  # noqa: F401,E402

django.setup()

from django.conf import settings  # noqa: E402
from django.core.asgi import get_asgi_application  # noqa: E402

from voice.server import router as voice_router  # noqa: E402

application = FastAPI(title="Employee Return Coordinator")
application.include_router(voice_router)


def _django_app():
    """`runserver` serves static files itself; an ASGI server does not.

    Without this the vendored htmx 404s and the chat page silently degrades to
    full-page reloads — it still works, which is exactly what makes it easy to
    miss. `ASGIStaticFilesHandler` reads straight from each app's static
    directory, so there is still no build step and no `collectstatic` to
    forget. In production this is a real static host's job, which is why it is
    conditioned on DEBUG rather than always on."""
    django_app = get_asgi_application()
    if settings.DEBUG:
        from django.contrib.staticfiles.handlers import ASGIStaticFilesHandler

        return ASGIStaticFilesHandler(django_app)
    return django_app


# Mounted last and at the root, so it catches everything the voice router did
# not claim. Starlette matches mounts in order, so a route added after this
# would be unreachable.
application.mount("/", _django_app())
