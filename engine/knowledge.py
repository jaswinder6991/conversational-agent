from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel


class Passage(BaseModel):
    """One retrieved extract, with enough provenance to cite it out loud.

    `source` is said to the employee ("that's from the temporary incapacity
    guide, section 4"), so it has to be a human phrase rather than a row id."""

    content: str
    source: str
    score: float = 0.0


class KnowledgeBase(Protocol):
    """Grounding for questions the *employee* asks back.

    A check-in is not a one-way interrogation — asked whether they have medical
    clearance, people reply "what is that, where do I get it?". Without a
    knowledge base the model answers from whatever it absorbed in training,
    which for a specific country's sick-leave rules is a confident guess. This
    seam lets a workflow answer from a real document instead.

    Deliberately one method. The engine does not know what an embedding is, and
    everything about *how* passages are found — whether to search at all, which
    model embeds the query, what counts as a good enough match — belongs to the
    implementation, not here."""

    async def search(self, query: str, *, limit: int = 3) -> list[Passage]:
        """Passages relevant to `query`, best first.

        Returning `[]` is ordinary and must stay cheap: most turns are answers
        rather than questions, and an unseeded or unreachable knowledge base is
        a degraded conversation, never a failed one. Implementations must not
        raise — a knowledge base that is down loses grounding, not the call."""
        ...


class NullKnowledgeBase:
    """The default: no knowledge base at all.

    Every workflow gets one of these unless something better is injected, so
    "no grounding" is a working configuration rather than a special case
    scattered through the engine as `if self._knowledge is not None`."""

    async def search(self, query: str, *, limit: int = 3) -> list[Passage]:
        return []
