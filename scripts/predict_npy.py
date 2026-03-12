import os
import numpy as np
import tensorflow as tf
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "model" / "signova_sentence_lstm_best.h5"
LABEL_MAP_PATH = PROJECT_ROOT / "model" / "label_map.json"
KEYPOINTS_DIR = PROJECT_ROOT / "dataset" / "keypoints"
MAX_SEQ = 100
FEATURES = 225

def pad_or_truncate(arr, max_len=MAX_SEQ):
    if arr.ndim != 2:
        return np.zeros((max_len, FEATURES), dtype=np.float32)
    n = arr.shape[0]
    if n >= max_len:
        return arr[:max_len]
    pad = np.zeros((max_len - n, FEATURES), dtype=np.float32)
    return np.concatenate([arr, pad], axis=0)

# Load model
print("Loading model:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)

# Load labels
with open(LABEL_MAP_PATH, "r", encoding="utf8") as f:
    label_map = json.load(f)
classes = label_map["classes"]

# Pick any .npy file for testing
all_files = list(KEYPOINTS_DIR.rglob("*.npy"))
if not all_files:
    raise SystemExit("No .npy files found in dataset/keypoints. Extract keypoints first.")

test_file = all_files[0]
print("Testing file:", test_file)

arr = np.load(test_file)
seq = pad_or_truncate(arr)
seq = np.expand_dims(seq, axis=0)  # shape (1,100,225)

pred = model.predict(seq)[0]
idx = np.argmax(pred)
conf = pred[idx]

print(f"\nPredicted: {classes[idx]}   Confidence: {conf:.3f}")
