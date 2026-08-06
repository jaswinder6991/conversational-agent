from __future__ import annotations

from engine.knowledge import Passage


class ScriptedKnowledgeBase:
    """Deterministic KnowledgeBase for tests — no embeddings, no DB, no network.

    Returns the same passages for any query it is asked, which is the point:
    the engine's contract is "hand me what you found", and a test that
    interrogates the query string would be testing the adapter's gating
    heuristic rather than the engine."""

    def __init__(self, passages: list[Passage] | None = None) -> None:
        self._passages = list(passages or [])
        self.queries: list[str] = []

    async def search(self, query: str, *, limit: int = 3) -> list[Passage]:
        self.queries.append(query)
        return list(self._passages[:limit])


class FailingKnowledgeBase:
    """A knowledge base that is down.

    A real implementation swallows its own failures (see PgVectorKnowledgeBase),
    but the engine must not depend on every implementation being that careful —
    a conversation is worth more than its grounding."""

    async def search(self, query: str, *, limit: int = 3) -> list[Passage]:
        raise RuntimeError("knowledge base unavailable")
