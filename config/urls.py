from django.contrib import admin
from django.urls import include, path

from chat import views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("chat/", include("chat.urls")),
    # `/` is a read-only index of every entry point. It used to redirect to
    # /chat/new/, which meant opening the root URL created a conversation.
    path("", views.home, name="home"),
]
