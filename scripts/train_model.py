import os
import tensorflow as tf
from model.training.dataset_loader import load_dataset
from model.training.lstm_model import build_model
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)

print("🔹 Loading dataset...")
X, y, encoder, class_weights = load_dataset()

print("X:", X.shape)
print("y:", y.shape)
print("Classes:", y.shape[1])

model = build_model(y.shape[1])

# FOCAL LOSS + LABEL SMOOTHING
loss = tf.keras.losses.CategoricalCrossentropy(
    label_smoothing=0.1
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=loss,
    metrics=["accuracy"]
)

os.makedirs("model/saved", exist_ok=True)

callbacks = [
    ModelCheckpoint(
        "model/saved/signova_best.h5",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        verbose=1
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )
]

print("🚀 Training started...")

model.fit(
    X, y,
    validation_split=0.2,
    epochs=60,
    batch_size=16,
    callbacks=callbacks,
    class_weight=class_weights,
    shuffle=True
)

model.save("model/saved/signova_final.h5")
print("✅ Training complete")
