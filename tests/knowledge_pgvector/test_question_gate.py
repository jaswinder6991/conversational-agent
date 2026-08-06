"""The retrieval gate — pure logic, no DB and no network.

It exists for latency, not correctness: embedding a query costs a round trip
and most turns are answers, not questions. These cases are the ones that
actually occur in the transcripts."""

from __future__ import annotations

import pytest

from knowledge_pgvector.gate import looks_like_a_question

QUESTIONS = [
    "what is that? where do i get it?",
    "¿qué es el alta médica?",
    "Do I have to come back the next day",
    "cuando me dan el alta tengo que volver",
    "Quién me paga mientras estoy de baja",
]

NOT_QUESTIONS = [
    "yes, I have it",
    "sí, la tengo",
    "morning",
    "I'll be back on the 8th of September",
    "612 345 678",
    "",
    "   ",
]


@pytest.mark.parametrize("text", QUESTIONS)
def test_questions_are_worth_a_lookup(text):
    assert looks_like_a_question(text) is True


@pytest.mark.parametrize("text", NOT_QUESTIONS)
def test_plain_answers_never_pay_for_a_lookup(text):
    assert looks_like_a_question(text) is False


def test_accented_spanish_question_words_still_match():
    """Transcribed speech loses accents constantly, so the check folds them."""
    assert looks_like_a_question("cuándo tengo que volver") is True
    assert looks_like_a_question("cuando tengo que volver") is True
