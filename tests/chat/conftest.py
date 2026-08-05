from __future__ import annotations

import pytest

from tests.support.fake_llm import slot_answering_provider


@pytest.fixture(autouse=True)
def inject_fake_llm(monkeypatch):
    """Views resolve their provider through llm_providers.factory, which now
    only ever builds a real OpenRouter client. Tests patch the view's binding
    directly rather than flipping a settings flag, so no keyless provider has
    to exist in shipped code purely to keep the suite offline — and there is no
    way for a developer's local .env to route these through a real network
    call."""
    provider = slot_answering_provider()
    monkeypatch.setattr("chat.views.get_llm_provider", lambda: provider)
    return provider
