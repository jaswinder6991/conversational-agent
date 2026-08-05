from django.apps import AppConfig


class PersistenceDjangoConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "persistence_django"
    verbose_name = "Persistence (Django ORM adapter)"
