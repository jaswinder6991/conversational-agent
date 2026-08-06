"""The application: chat, voice and the admin, one Django ASGI process.

    uvicorn config.asgi:application

Everything is a Django view, including the voice signalling endpoint
(`voice/server.py`) — but a voice call is a long-lived task on this process's
event loop, which is why the app is served by uvicorn rather than `runserver`:
runserver gives each request a throwaway event loop, so chat would work and a
call would die the moment the offer response was sent.
"""

import os

from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

django_app = get_asgi_application()

from django.conf import settings  # noqa: E402

if settings.DEBUG:
    # `runserver` serves static files itself; an ASGI server does not. Without
    # this the vendored htmx 404s and the chat page silently degrades to
    # full-page reloads. `ASGIStaticFilesHandler` reads straight from each
    # app's static directory, so there is no build step and no `collectstatic`
    # to forget. In production static files are a real static host's job,
    # which is why this is conditioned on DEBUG.
    from django.contrib.staticfiles.handlers import ASGIStaticFilesHandler

    application = ASGIStaticFilesHandler(django_app)
else:
    application = django_app
