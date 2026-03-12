from django.shortcuts import render
import json
import numpy as np
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

from .predict_engine import predict_sequence
from .gemini_translate import translate_text


def dashboard(request):
    return render(request, "inference/index.html")


@csrf_exempt
def predict_view(request):

    if request.method == "POST":

        data = json.loads(request.body)

        sequence = np.array(data["sequence"])

        prediction, confidence = predict_sequence(sequence)

        return JsonResponse({
            "prediction": prediction,
            "confidence": confidence
        })


@csrf_exempt
def translate_view(request):

    if request.method == "POST":

        data = json.loads(request.body)

        text = data["text"]

        language = data["language"]

        translation = translate_text(text, language)

        return JsonResponse({
            "translation": translation
        })