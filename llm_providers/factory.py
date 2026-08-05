from __future__ import annotations

from django.conf import settings

from engine.llm import LLMProvider
from llm_providers.openrouter_provider import OpenRouterLLMProvider


def get_llm_provider() -> LLMProvider:
    """The one place a Django setting decides which LLMProvider to construct.
    Swapping LLM_PROVIDER is a config change; nothing else in chat/ or voice/
    branches on which provider is active.

    There is deliberately no keyless 'fake' option here. An earlier version
    shipped a keyword-matching HeuristicLLMProvider as the *default* so the app
    would run with no API key — but it was a second conversation engine living
    outside engine/, it forced a `question` field into SlotDefinition that the
    real provider never read, and it meant the documented quick-start showed a
    reviewer a rigid keyword bot rather than the actual system. Deterministic
    fakes belong in the test suite (tests/support/fake_llm.py), not in the
    shipped provider set."""
    if settings.LLM_PROVIDER == "openrouter":
        return OpenRouterLLMProvider(
            api_key=settings.OPENROUTER_API_KEY,
            model=settings.OPENROUTER_MODEL,
            timeout=settings.LLM_TIMEOUT_SECONDS,
        )
    raise ValueError(
        f"unknown LLM_PROVIDER {settings.LLM_PROVIDER!r} — expected 'openrouter'. "
        "Tests inject a provider directly rather than going through this factory."
    )
