import numpy as np
import tensorflow as tf
import json

MODEL_PATH = "../model/saved/signova_best.h5"
LABEL_MAP_PATH = "../model/utils/label_map.json"

# Load model once
model = tf.keras.models.load_model(MODEL_PATH)

# Load label map
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)

index_to_label = {int(k): v for k, v in label_map.items()}


CONFIDENCE_THRESHOLD = 0.70


def predict_sequence(sequence):
    """
    sequence shape expected:
    (30, 225)
    """

    sequence = np.array(sequence)

    # reshape for model
    input_data = np.expand_dims(sequence, axis=0)

    probs = model.predict(input_data, verbose=0)[0]

    best_idx = np.argmax(probs)
    confidence = probs[best_idx]

    if confidence >= CONFIDENCE_THRESHOLD:
        return index_to_label[best_idx], float(confidence)

    return "Uncertain", float(confidence)