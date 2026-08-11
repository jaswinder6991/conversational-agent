from __future__ import annotations

from datetime import timedelta
from uuid import UUID

from django.db import models
from django.utils import timezone

# How long a claim may sit unfinished before another submission may take it
# over. Sized off the worst case a turn can legitimately take, not off the
# typical one: a turn makes two OpenRouter calls concurrently and a *completing*
# turn makes a third for the final synthesis, each of which can burn
# LLM_TIMEOUT_SECONDS (30) once per retry (DEFAULT_MAX_RETRIES = 1) — roughly
# two minutes before anything has gone wrong. A lease shorter than that would
# expire mid-turn and let a duplicate through in exactly the slow case the
# claim exists to protect. Overshooting costs nothing: the only thing a
# too-long lease delays is recovery from a process that died mid-turn, which is
# rare and which a page reload resolves anyway.
CLAIM_LEASE = timedelta(minutes=5)


class TurnClaim(models.Model):
    """One row per (conversation, turn_index) that an HTTP submission has begun.

    This is the idempotency key for a chat turn, derived on the server rather
    than sent by the client: "advance conversation C from turn N" is the entire
    identity of the intent, and both halves are already in the request. So
    nothing about the request contract changes — the existing form, curl, and
    every test that posts a bare `{message, turn_index}` are deduplicated
    without knowing this exists.

    It is not a replacement for `save_turn`'s turn_index guard, which remains
    the arbiter of what may actually be written. It is the guard that guard
    cannot be: `save_turn` runs *after* the turn's model calls, so it rejects a
    double-submitted turn having already spent ~4s and two OpenRouter calls.
    Claiming the pair up front is a single atomic INSERT, so the duplicate is
    refused before any of that is spent.

    The claim must be committed before the turn runs, or a concurrent
    submission cannot see it and this silently becomes a no-op. That holds
    today because the view runs in autocommit — there is no ATOMIC_REQUESTS and
    no transaction spanning the turn. Anything that wraps the view in one has
    to move this out of it.

    Deliberately in `chat` rather than `persistence_django`: it deduplicates
    HTTP requests and no part of a conversation's record depends on it. The
    voice path never touches it — a pipeline owns one conversation and cancels
    its own in-flight turn (voice/engine_processor.py).

    Trade-off worth naming: a derived key cannot tell "retry of my exact
    request" apart from "a different message at the same turn_index". Both
    collapse to one advance, which is the invariant wanted here — but a client
    that genuinely needs the distinction would have to supply its own key.
    """

    conversation = models.ForeignKey(
        "persistence_django.Conversation", on_delete=models.CASCADE, related_name="turn_claims"
    )
    turn_index = models.PositiveIntegerField()
    claimed_at = models.DateTimeField()

    class Meta:
        constraints = [
            # The whole mechanism. Two concurrent submissions of the same turn
            # both reach the INSERT; the database picks one.
            models.UniqueConstraint(
                fields=["conversation", "turn_index"], name="one_claim_per_turn"
            ),
        ]

    def __str__(self) -> str:
        return f"{self.conversation_id} turn {self.turn_index}"

    @classmethod
    def claim(cls, conversation_id: UUID, turn_index: int) -> bool:
        """True if this caller may run the turn, False if someone already is or
        already has.

        Claims are kept after a successful turn rather than deleted. Keeping
        them costs one row per turn — the same order as the messages the turn
        writes, cascade-deleted with the conversation — and deleting them would
        reopen the window for a duplicate that arrives late.
        """
        now = timezone.now()
        _, created = cls.objects.get_or_create(
            conversation_id=conversation_id,
            turn_index=turn_index,
            defaults={"claimed_at": now},
        )
        if created:
            return True
        # Expired lease: the previous holder died without releasing. The filter
        # is part of the UPDATE, so two callers racing to take over the same
        # dead claim cannot both see a rowcount of 1.
        return cls.objects.filter(
            conversation_id=conversation_id,
            turn_index=turn_index,
            claimed_at__lt=now - CLAIM_LEASE,
        ).update(claimed_at=now) == 1

    @classmethod
    def release(cls, conversation_id: UUID, turn_index: int) -> None:
        """Give the claim back after a turn that raised, so the same submission
        can be retried immediately instead of waiting out the lease. Not for a
        turn that lost the store's concurrency race: that one did happen, it
        simply lost, and it must keep its claim."""
        cls.objects.filter(conversation_id=conversation_id, turn_index=turn_index).delete()
