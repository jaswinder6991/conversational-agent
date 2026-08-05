from django.urls import path

from chat import views

app_name = "chat"

urlpatterns = [
    path("new/", views.new_conversation, name="new_conversation"),
    path("<uuid:conversation_id>/", views.conversation_detail, name="conversation"),
]
