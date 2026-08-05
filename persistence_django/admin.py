import json

from django.contrib import admin
from django.utils.html import format_html
from django.utils.safestring import mark_safe

from persistence_django.models import Conversation, ConversationEvent, ConversationMessage

# The engine's slot statuses, coloured so a conversation's state reads at a
# glance. This is the admin's real job here: `slots` is a JSONB blob, and the
# whole point of the platform is the state machine inside it.
_STATUS_COLOURS = {
    "filled": "#137333",
    "open": "#8a6d00",
    "needs_clarification": "#b06000",
    "deferred": "#a50e0e",
    "refused": "#a50e0e",
    "not_applicable": "#5f6368",
}


class ConversationMessageInline(admin.TabularInline):
    model = ConversationMessage
    extra = 0
    readonly_fields = ("turn_index", "role", "content", "created_at")
    can_delete = False
    ordering = ("created_at", "id")


class ConversationEventInline(admin.TabularInline):
    model = ConversationEvent
    extra = 0
    readonly_fields = ("turn_index", "event_type", "slot_name", "detail", "occurred_at")
    can_delete = False
    ordering = ("id",)


@admin.register(Conversation)
class ConversationAdmin(admin.ModelAdmin):
    list_display = (
        "short_id",
        "employee",
        "workflow_name",
        "turn_index",
        "is_complete",
        "sentiment",
        "created_at",
    )
    list_filter = ("workflow_name", "is_complete", "sentiment")
    date_hierarchy = "created_at"
    ordering = ("-created_at",)
    readonly_fields = (
        "id",
        "workflow_name",
        "created_at",
        "updated_at",
        "completed_at",
        "slot_state",
        "structured_output_pretty",
        "slots",
        "context",
        "structured_output",
    )
    inlines = [ConversationMessageInline, ConversationEventInline]

    fieldsets = (
        (None, {"fields": ("id", "workflow_name", "turn_index", "is_complete", "context")}),
        ("Slot state", {"fields": ("slot_state",)}),
        ("Result", {"fields": ("conversation_summary", "sentiment", "structured_output_pretty")}),
        (
            "Raw",
            {
                "classes": ("collapse",),
                "fields": ("slots", "structured_output", "created_at", "updated_at", "completed_at"),
            },
        ),
    )

    @admin.display(description="conversation")
    def short_id(self, obj) -> str:
        return str(obj.id)[:8]

    @admin.display(description="employee")
    def employee(self, obj) -> str:
        return (obj.context or {}).get("employee_name", "—")

    @admin.display(description="Slots")
    def slot_state(self, obj):
        """The engine's state machine, rendered. Shows why a conversation ended
        where it did — which slots filled, which were deferred after retries,
        and which went not-applicable because a branch predicate closed."""
        slots = obj.slots or {}
        if not slots:
            return "—"
        rows = []
        for name, slot in slots.items():
            status = str(slot.get("status", "?"))
            colour = _STATUS_COLOURS.get(status, "#5f6368")
            value = slot.get("value")
            attempts = slot.get("attempts", 0)
            rows.append(
                format_html(
                    "<tr>"
                    "<td style='padding:2px 12px 2px 0'><code>{}</code></td>"
                    "<td style='padding:2px 12px 2px 0;color:{};font-weight:600'>{}</td>"
                    "<td style='padding:2px 12px 2px 0'>{}</td>"
                    "<td style='padding:2px 0;color:#5f6368'>{}</td>"
                    "</tr>",
                    name,
                    colour,
                    status,
                    "—" if value is None else str(value),
                    f"{attempts} retries" if attempts else "",
                )
            )
        return mark_safe(f"<table>{''.join(rows)}</table>")

    @admin.display(description="Structured output")
    def structured_output_pretty(self, obj):
        if not obj.structured_output:
            return "— (not finalized)"
        return mark_safe(
            "<pre style='margin:0;white-space:pre-wrap'>{}</pre>".format(
                json.dumps(obj.structured_output, indent=2)
            )
        )
