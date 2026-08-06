from django.apps import AppConfig


class KnowledgePgvectorConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "knowledge_pgvector"
    verbose_name = "Knowledge base (pgvector adapter)"
