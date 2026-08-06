from django.contrib import admin
from django.urls import include, path

from chat import views
from voice import server as voice_server

urlpatterns = [
    path("admin/", admin.site.urls),
    path("chat/", include("chat.urls")),
    # WebRTC signalling for voice calls — an async view, so it needs an ASGI
    # server (uvicorn via run.sh); see voice/server.py.
    path("api/offer", voice_server.offer, name="voice_offer"),
    # `/` is a read-only index of every entry point — visiting it must never
    # create a conversation.
    path("", views.home, name="home"),
]
