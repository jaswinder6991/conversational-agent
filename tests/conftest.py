"""Makes a bare `pytest` do something useful.

`tests/engine`, `tests/workflows`, `tests/llm_providers` and `tests/voice` run
with no Django, no database and no network — that is a property worth keeping,
so `DJANGO_SETTINGS_MODULE` is deliberately not set in `pyproject.toml`.

The cost of that is `tests/persistence_django` and `tests/chat`, which import
Django models at module scope and therefore fail at *collection* time when the
setting is absent. A collection error aborts the whole run, so without this
file a bare `pytest` reports three errors and runs zero tests — which looks
like a broken repository rather than a deliberate split.

So: skip those two directories when Django isn't configured, and say why.
Setting `DJANGO_SETTINGS_MODULE` collects them normally, and CI is expected to
run both halves.
"""

from __future__ import annotations

import os

_NEEDS_DJANGO = ("persistence_django", "chat")

_django_configured = bool(os.environ.get("DJANGO_SETTINGS_MODULE"))

collect_ignore = [] if _django_configured else list(_NEEDS_DJANGO)


def pytest_report_header() -> str:
    if _django_configured:
        return "django: configured — running the full suite"
    return (
        "django: DJANGO_SETTINGS_MODULE not set — skipping tests/{} "
        "(see README 'Tests' to run them against Postgres)".format(
            ", tests/".join(_NEEDS_DJANGO)
        )
    )
