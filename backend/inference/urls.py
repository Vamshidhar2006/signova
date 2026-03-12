from django.urls import path
from .views import dashboard, predict_view, translate_view

urlpatterns = [
    path("", dashboard),
    path("predict/", predict_view),
    path("translate/", translate_view),
]