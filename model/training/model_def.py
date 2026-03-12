from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv1D, BatchNormalization,
    Bidirectional, LSTM, Dense, Dropout
)
from tensorflow.keras.optimizers import Adam

def build_model(input_shape, num_classes):
    model = Sequential([
        Input(shape=input_shape),

        Conv1D(128, 3, activation="relu"),
        BatchNormalization(),

        Conv1D(256, 3, activation="relu"),
        BatchNormalization(),

        Bidirectional(LSTM(128, return_sequences=False)),

        Dense(256, activation="relu"),
        Dropout(0.5),

        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
