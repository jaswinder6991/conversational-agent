from django.urls import path

from chat import views

app_name = "chat"

urlpatterns = [
    path("new/", views.new_conversation, name="new_conversation"),
    path("<uuid:conversation_id>/", views.conversation_detail, name="conversation"),
    path("<uuid:conversation_id>/voice/", views.voice_call, name="voice"),
    path("<uuid:conversation_id>/transcript.json", views.transcript_json, name="transcript"),
]
