from django.db import models
from pgvector.django import HnswIndex, VectorField

EMBEDDING_DIMENSIONS = 1536
"""Fixed by the embedding model (`text-embedding-3-small`).

A vector column has a declared width, so this is not a tuning knob: changing
the embedding model means a migration *and* a re-seed, because vectors from two
different models are not comparable and a mismatched width simply fails to
insert. Kept as a named constant so the coupling is visible in one place."""


class PolicyChunk(models.Model):
    """One retrievable passage of a source document.

    Seeded offline by `manage.py seed_policy_kb` and read-only at conversation
    time. An empty table is a supported state — retrieval returns nothing and
    the agent behaves exactly as it did before the knowledge base existed."""

    document = models.CharField(max_length=200)
    """Human-readable document title — half of what the agent says out loud."""

    section = models.CharField(max_length=300, blank=True)
    """Nearest heading above the chunk; the other half of the citation."""

    page = models.IntegerField(null=True, blank=True)
    content = models.TextField()
    embedding = VectorField(dimensions=EMBEDDING_DIMENSIONS)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            # HNSW with cosine distance, matching how the store queries. Built
            # on a table of a few hundred rows it is barely necessary — it is
            # here because the query shape should not have to change if the
            # corpus grows, and an unindexed vector scan is the thing that
            # would otherwise quietly become the slowest part of a turn.
            HnswIndex(
                name="policy_chunk_embedding_idx",
                fields=["embedding"],
                m=16,
                ef_construction=64,
                opclasses=["vector_cosine_ops"],
            ),
        ]

    def __str__(self) -> str:
        return f"{self.document} — {self.section or 'p.' + str(self.page)}"
