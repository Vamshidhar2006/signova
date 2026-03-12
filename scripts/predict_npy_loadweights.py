# scripts/predict_npy_loadweights.py
import os, json, sys
import numpy as np
import tensorflow as tf
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_WEIGHTS = PROJECT_ROOT / "model" / "signova_sentence_lstm_best.h5"
LABEL_MAP = PROJECT_ROOT / "model" / "label_map.json"
KEYPOINTS_DIR = PROJECT_ROOT / "dataset" / "keypoints"

# Config (must match training)
MAX_SEQ = 100
FEATURES = (33 + 21 + 21) * 3  # 225

def pad_or_truncate(arr, max_len=MAX_SEQ):
    if arr.ndim != 2:
        return np.zeros((max_len, FEATURES), dtype=np.float32)
    n = arr.shape[0]
    if n >= max_len:
        return arr[:max_len]
    pad = np.zeros((max_len - n, arr.shape[1]), dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)

# --- Build model architecture (must match exactly what was trained) ---
def build_model(num_classes):
    inp = tf.keras.Input(shape=(MAX_SEQ, FEATURES), name="keypoints")
    x = tf.keras.layers.Masking(mask_value=0.0)(inp)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(128, return_sequences=True))(x)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs=inp, outputs=out)
    return model

# --- main ---
if not MODEL_WEIGHTS.exists():
    print("ERROR: model weights not found at", MODEL_WEIGHTS)
    sys.exit(1)
if not LABEL_MAP.exists():
    print("ERROR: label map (model/label_map.json) not found.")
    sys.exit(1)

with open(LABEL_MAP, "r", encoding="utf8") as f:
    labels = json.load(f).get("classes", [])
num_classes = len(labels)
print("Num classes:", num_classes)

# build model and load weights
model = build_model(num_classes)
try:
    # load_weights works when HDF5 contains 'model_weights' group (standard Keras .h5)
    model.load_weights(str(MODEL_WEIGHTS))
    print("Loaded weights from", MODEL_WEIGHTS)
except Exception as e:
    print("Failed to load weights:", e)
    print("As a fallback you may need to re-save the model weights during training or use the full-model load.")
    raise

# pick a sample .npy
all_npy = list(KEYPOINTS_DIR.rglob("*.npy"))
if not all_npy:
    print("No .npy files found in dataset/keypoints. Run extraction first.")
    sys.exit(1)

sample = all_npy[0]
print("Testing on:", sample)
arr = np.load(sample)
seq = pad_or_truncate(arr)
seq = np.expand_dims(seq, axis=0).astype(np.float32)  # (1, MAX_SEQ, FEATURES)

pred = model.predict(seq, verbose=0)[0]
idx = int(np.argmax(pred))
conf = float(pred[idx])

print(f"Predicted: {labels[idx]}   Confidence: {conf:.4f}")
