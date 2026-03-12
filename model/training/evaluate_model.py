import numpy as np
from tensorflow.keras.models import load_model
from dataset_loader import load_dataset

print("🔹 Loading dataset...")
X, y, _ = load_dataset()

print("🔹 Loading model...")
model = load_model("model/saved/signova_best.h5")

loss, acc = model.evaluate(X, y, verbose=0)
print(f"📊 Top-1 Accuracy: {acc * 100:.2f}%")
