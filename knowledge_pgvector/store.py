from __future__ import annotations

import logging
import os

from asgiref.sync import sync_to_async
from django.conf import settings
from openai import AsyncOpenAI
from pgvector.django import CosineDistance

from engine.knowledge import Passage
from knowledge_pgvector.gate import looks_like_a_question
from knowledge_pgvector.models import PolicyChunk
from persistence_django.db import releasing

logger = logging.getLogger(__name__)

# Same override as llm_providers.openrouter_provider — see the note there.
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")


class PgVectorKnowledgeBase:
    """KnowledgeBase over a pgvector table (see `engine.knowledge`).

    Nothing here can fail a conversation. An unseeded table, a missing
    extension, an embedding call that times out — each returns no passages and
    the agent carries on ungrounded, which is exactly how it behaved before
    this existed. That is why `search` catches broadly: a knowledge base is an
    enhancement, and an enhancement that can end a call is a liability."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        min_score: float | None = None,
        client: AsyncOpenAI | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._model = model or settings.EMBEDDING_MODEL
        self._min_score = (
            min_score if min_score is not None else settings.KNOWLEDGE_MIN_SCORE
        )
        self._client = client or AsyncOpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=api_key or settings.OPENROUTER_API_KEY,
            timeout=timeout,
            max_retries=0,
        )

    async def search(self, query: str, *, limit: int = 3) -> list[Passage]:
        if not looks_like_a_question(query):
            return []
        try:
            embedding = await self._embed(query)
            return await self._nearest(embedding, limit)
        except Exception:
            logger.warning("knowledge base lookup failed; continuing without it", exc_info=True)
            return []

    async def _embed(self, text: str) -> list[float]:
        response = await self._client.embeddings.create(model=self._model, input=text)
        return response.data[0].embedding

    # Released for the same reason the persistence store releases: retrieval
    # runs *before* the turn dispatches its LLM calls, so a connection left
    # open here is held across all of them.
    @sync_to_async(thread_sensitive=True)
    @releasing
    def _nearest(self, embedding: list[float], limit: int) -> list[Passage]:
        """Cosine distance, converted to a similarity score.

        Django ORM rather than raw SQL because pgvector ships the lookup, and
        `sync_to_async` for the same reason the persistence adapter uses it:
        the ORM refuses to run inside an event loop, and a voice call drives
        this from one."""
        rows = (
            PolicyChunk.objects.annotate(distance=CosineDistance("embedding", embedding))
            .order_by("distance")[:limit]
        )
        passages = []
        for row in rows:
            score = 1.0 - float(row.distance)
            # Below the floor is worse than nothing: an irrelevant extract in
            # the prompt invites an answer grounded in the wrong paragraph,
            # which reads more authoritative than an honest "I'll find out".
            if score < self._min_score:
                continue
            passages.append(
                Passage(content=row.content, source=_cite(row), score=score)
            )
        return passages


def _cite(row: PolicyChunk) -> str:
    parts = [row.document]
    if row.section:
        parts.append(row.section)
    if row.page is not None:
        parts.append(f"p. {row.page}")
    return ", ".join(parts)
