import numpy as np
from tensorflow.keras.models import load_model

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.training.dataset_loader import load_dataset

from sklearn.metrics import accuracy_score

print("🔹 Loading dataset...")
X, y, encoder, _ = load_dataset()   # ← FIX IS HERE

print("🔹 Loading trained model...")
model = load_model("model/saved/signova_best.h5")

# Predictions
y_pred = model.predict(X, verbose=0)
y_true = y.argmax(axis=1)
y_pred_cls = y_pred.argmax(axis=1)

acc = accuracy_score(y_true, y_pred_cls) * 100
print(f"📊 Final Accuracy: {acc:.2f}%")
