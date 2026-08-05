from __future__ import annotations

import pytest

from tests.support.fake_llm import slot_answering_provider


@pytest.fixture
def fake_llm():
    return slot_answering_provider()
