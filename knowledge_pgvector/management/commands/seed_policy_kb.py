"""Seed the knowledge base from a PDF. Optional — the app runs without it.

    python manage.py seed_policy_kb
    python manage.py seed_policy_kb --pdf docs/other-policy.pdf --title "Other policy"

Deliberately a one-off script rather than part of startup. Embedding a document
is slow, costs money, needs a key, and produces the same vectors every time —
running it on every boot would make a reviewer wait for a result that never
changes. Retrieval is the interesting half and it is what runs live; this is
just how the corpus gets there.
"""

from __future__ import annotations

import re
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from openai import OpenAI
from pypdf import PdfReader

from knowledge_pgvector.models import PolicyChunk

DEFAULT_PDF = Path("knowledge_pgvector/documents/guia-incapacidad-temporal-ugt.pdf")
DEFAULT_TITLE = "Guía de Incapacidad Temporal (UGT)"

# Roughly 1200 characters, which lands near 300 tokens of Spanish prose. Big
# enough that a rule survives with the sentence that qualifies it, small enough
# that three of them fit in a prompt without crowding out the conversation.
TARGET_CHARS = 1200
OVERLAP_CHARS = 200

# Batched because embedding endpoints charge per token but bill round trips in
# latency, and a 50-page document is a few hundred chunks.
BATCH_SIZE = 64

_HEADING = re.compile(r"^\s*(?:[A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ \d.,'\-]{6,80})\s*$")


class Command(BaseCommand):
    help = "Embed a policy PDF into the pgvector knowledge base (optional setup)."

    def add_arguments(self, parser):
        parser.add_argument("--pdf", default=str(DEFAULT_PDF))
        parser.add_argument("--title", default=DEFAULT_TITLE)
        parser.add_argument(
            "--replace",
            action="store_true",
            help="Delete existing chunks for this document title before seeding.",
        )

    def handle(self, *args, **options):
        pdf_path = Path(options["pdf"])
        title = options["title"]

        if not pdf_path.exists():
            raise CommandError(f"no PDF at {pdf_path}")
        if not settings.OPENROUTER_API_KEY:
            raise CommandError("OPENROUTER_API_KEY is required to embed the document")

        existing = PolicyChunk.objects.filter(document=title)
        if existing.exists():
            if not options["replace"]:
                raise CommandError(
                    f"{existing.count()} chunks already seeded for {title!r}. "
                    "Re-run with --replace to rebuild them."
                )
            deleted, _ = existing.delete()
            self.stdout.write(f"removed {deleted} existing chunks")

        self.stdout.write(f"reading {pdf_path}")
        chunks = list(_chunk_pdf(pdf_path))
        if not chunks:
            raise CommandError("no extractable text — is this a scanned PDF?")
        self.stdout.write(f"{len(chunks)} chunks; embedding with {settings.EMBEDDING_MODEL}")

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=settings.OPENROUTER_API_KEY,
            timeout=60.0,
        )

        rows = []
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            response = client.embeddings.create(
                model=settings.EMBEDDING_MODEL, input=[c["content"] for c in batch]
            )
            # Not zip(): the API is documented to return embeddings in input
            # order, but each item carries its index and trusting the order
            # would misattribute every vector in the batch if that changed.
            by_index = {item.index: item.embedding for item in response.data}
            for offset, chunk in enumerate(batch):
                rows.append(
                    PolicyChunk(
                        document=title,
                        section=chunk["section"],
                        page=chunk["page"],
                        content=chunk["content"],
                        embedding=by_index[offset],
                    )
                )
            self.stdout.write(f"  embedded {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")

        PolicyChunk.objects.bulk_create(rows)
        self.stdout.write(self.style.SUCCESS(f"seeded {len(rows)} chunks from {title!r}"))


def _chunk_pdf(path: Path):
    """Page-aware chunks with the nearest heading attached.

    Chunking on character count with overlap rather than anything cleverer:
    the retrieval unit only has to be big enough to answer a question and small
    enough to cite. Page and heading are carried along because they are what
    the agent says out loud — an extract nobody can locate in the source
    document is barely better than an unsourced claim."""
    reader = PdfReader(str(path))
    section = ""

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue

        lines = [line.strip() for line in text.splitlines()]
        for line in lines:
            if _HEADING.match(line):
                section = line.strip()[:300]

        body = re.sub(r"\s+", " ", " ".join(lines)).strip()
        start = 0
        while start < len(body):
            piece = body[start : start + TARGET_CHARS]
            # Short trailing fragments are noise on their own — they carry no
            # complete statement and dilute the top-k with near-empty matches.
            if len(piece.strip()) >= 200:
                yield {"content": piece.strip(), "section": section, "page": page_number}
            start += TARGET_CHARS - OVERLAP_CHARS
