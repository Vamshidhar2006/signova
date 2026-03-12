import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, Dropout, Bidirectional, LSTM,
    LayerNormalization, Attention
)
from tensorflow.keras.models import Model

def build_model(num_classes):
    inp = Input(shape=(30, 225))

    x = Bidirectional(LSTM(256, return_sequences=True))(inp)
    x = LayerNormalization()(x)
    x = Dropout(0.4)(x)

    x = Bidirectional(LSTM(128, return_sequences=True))(x)
    x = LayerNormalization()(x)
    x = Dropout(0.3)(x)

    # Temporal attention
    attn = Attention()([x, x])
    x = tf.reduce_mean(attn, axis=1)

    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)

    out = Dense(num_classes, activation="softmax")(x)

    model = Model(inp, out)
    return model
