"""Whether a turn is worth a knowledge-base lookup at all.

Separate from `store.py` because it depends on nothing — no Django, no
database, no network — which is what lets it be tested in the suite that runs
without any of those. It is also the only part of retrieval with a judgement
call in it, so it earns its own file.
"""

from __future__ import annotations

import re

_QUESTION_WORDS = {
    # English
    "what", "why", "how", "when", "where", "who", "which", "can", "could",
    "should", "do", "does", "is", "are", "will", "would", "am",
    # Spanish. Written unaccented because the check folds accents first —
    # transcribed speech loses them constantly.
    "que", "por", "como", "cuando", "donde", "quien", "cual", "cuales",
    "puedo", "puede", "tengo", "hay", "necesito", "debo", "cuanto",
}

_ACCENTS = str.maketrans("áéíóúü", "aeiouu")


def looks_like_a_question(text: str) -> bool:
    """The gate exists for latency, not correctness.

    Embedding a query costs a round trip, and the overwhelming majority of
    turns are answers — "yes", "the 8th of September", "morning" — where
    retrieval could only add delay to a live call. A question mark or an
    opening question word covers what actually turns up in transcripts, and
    the cost of guessing wrong is a search that finds nothing, or a grounded
    answer not offered.

    Deliberately a heuristic rather than a model call: asking an LLM whether to
    ask an LLM puts a second round trip on the critical path to save one."""
    stripped = text.strip()
    if not stripped:
        return False
    if "?" in stripped or "¿" in stripped:
        return True
    words = re.findall(r"[a-zñáéíóúü]+", stripped.lower())
    if not words:
        return False
    return words[0].translate(_ACCENTS) in _QUESTION_WORDS
