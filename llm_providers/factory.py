from __future__ import annotations

from django.conf import settings

from engine.llm import LLMProvider
from llm_providers.openrouter_provider import OpenRouterLLMProvider


def get_llm_provider() -> LLMProvider:
    """The one place a Django setting decides which LLMProvider to construct.
    Swapping LLM_PROVIDER is a config change; nothing else in chat/ or voice/
    branches on which provider is active.

    There is deliberately no keyless 'fake' option here. Deterministic fakes
    belong in the test suite (tests/support/fake_llm.py), not in the shipped
    provider set."""
    if settings.LLM_PROVIDER == "openrouter":
        return OpenRouterLLMProvider(
            api_key=settings.OPENROUTER_API_KEY,
            reply_model=settings.OPENROUTER_REPLY_MODEL,
            extraction_model=settings.OPENROUTER_EXTRACTION_MODEL,
            timeout=settings.LLM_TIMEOUT_SECONDS,
        )
    raise ValueError(
        f"unknown LLM_PROVIDER {settings.LLM_PROVIDER!r} — expected 'openrouter'. "
        "Tests inject a provider directly rather than going through this factory."
    )
