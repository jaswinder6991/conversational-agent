import uuid

from django.db import models


class Conversation(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    workflow_name = models.CharField(max_length=100)
    turn_index = models.IntegerField(default=0)
    slots = models.JSONField(default=dict)
    context = models.JSONField(default=dict)
    is_complete = models.BooleanField(default=False)
    # Engine bookkeeping rather than conversation content: how many consecutive
    # turns recorded nothing. It lives here rather than in `context`, which is
    # what the organisation knew before the call and is read back to employees.
    turns_without_progress = models.IntegerField(default=0)
    structured_output = models.JSONField(null=True, blank=True)
    conversation_summary = models.TextField(null=True, blank=True)
    sentiment = models.CharField(max_length=20, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            # Backs the default ordering above, which every admin list view and
            # any "recent conversations" query pays for.
            models.Index(fields=["-created_at"], name="conv_created_desc_idx"),
            # Backs "one workflow's conversations, newest first" — the shape the
            # admin's workflow filter produces, and the shape a per-tenant
            # dashboard would use once there is more than one workflow.
            models.Index(fields=["workflow_name", "-created_at"], name="conv_workflow_created_idx"),
        ]

    def __str__(self) -> str:
        return f"{self.workflow_name} / {self.id}"


class ConversationMessage(models.Model):
    ROLE_CHOICES = [("agent", "agent"), ("user", "user"), ("system", "system")]

    conversation = models.ForeignKey(Conversation, related_name="messages", on_delete=models.CASCADE)
    turn_index = models.IntegerField()
    role = models.CharField(max_length=10, choices=ROLE_CHOICES)
    content = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]
        indexes = [
            # The hottest query in the system: DjangoPersistenceStore.load_transcript
            # runs `messages.order_by("created_at", "id")` on every turn of every
            # conversation, on both surfaces. Field order matches that order_by
            # exactly so the index can satisfy it without a sort.
            models.Index(fields=["conversation", "created_at", "id"], name="msg_conv_created_idx"),
        ]
        constraints = [
            # A turn writes at most one message per role: the greeting is one
            # agent message at turn 0, and every turn after that is one user
            # message and one agent reply at the same index. save_turn's
            # `turn_index <= row.turn_index` guard already rejects a replay
            # before it can insert, so this is defence in depth rather than the
            # primary mechanism — but it is the only one the database enforces,
            # and it would catch a future writer that bypasses the store.
            models.UniqueConstraint(
                fields=["conversation", "turn_index", "role"],
                name="one_message_per_role_per_turn",
            ),
        ]


class ConversationEvent(models.Model):
    conversation = models.ForeignKey(Conversation, related_name="events", on_delete=models.CASCADE)
    turn_index = models.IntegerField()
    event_type = models.CharField(max_length=40)
    slot_name = models.CharField(max_length=100, null=True, blank=True)
    detail = models.JSONField(default=dict)
    occurred_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["occurred_at", "id"]
        indexes = [
            # Reading one conversation's event log in order — the admin inline,
            # and what an eval harness would replay.
            models.Index(fields=["conversation", "occurred_at", "id"], name="event_conv_time_idx"),
        ]
