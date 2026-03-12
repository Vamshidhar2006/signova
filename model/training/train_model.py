import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import (
    ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
)
from dataset_loader import load_dataset
from model_def import build_model

SAVE_DIR = "model/saved"
os.makedirs(SAVE_DIR, exist_ok=True)

print("🔹 Loading dataset...")
X, y, encoder = load_dataset()

print("X:", X.shape)
print("y:", y.shape)
print("Classes:", len(encoder.classes_))

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y.argmax(axis=1)
)

model = build_model(X.shape[1:], y.shape[1])

callbacks = [
    ModelCheckpoint(
        os.path.join(SAVE_DIR, "signova_best.h5"),
        monitor="val_accuracy",
        save_best_only=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        verbose=1
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True
    )
]

print("🚀 Training started...")
model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    callbacks=callbacks
)

model.save(os.path.join(SAVE_DIR, "signova_final.h5"))
print("✅ Training complete")
