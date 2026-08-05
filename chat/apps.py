from django.apps import AppConfig


class ChatConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "chat"

    def ready(self) -> None:
        # Triggers workflow self-registration into engine.registry — the only
        # place a concrete workflow module gets imported at startup. engine/
        # itself never imports workflows/, so this list is the entire cost of
        # adding a workflow to the platform.
        import workflows.employee_return.definition  # noqa: F401
        import workflows.internal_mobility.definition  # noqa: F401
