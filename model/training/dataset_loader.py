import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

DATA_DIR = "dataset/keypoints"
SEQ_LEN = 30

def load_dataset():
    X, y = [], []

    for label in sorted(os.listdir(DATA_DIR)):
        label_path = os.path.join(DATA_DIR, label)
        if not os.path.isdir(label_path):
            continue

        for file in os.listdir(label_path):
            if not file.endswith(".npy"):
                continue

            data = np.load(os.path.join(label_path, file))

            # Sliding window
            for i in range(len(data) - SEQ_LEN + 1):
                window = data[i:i + SEQ_LEN]
                X.append(window)
                y.append(label)

    X = np.array(X)

    # Normalize keypoints
    mean = X.mean(axis=(0, 1))
    std = X.std(axis=(0, 1)) + 1e-6
    X = (X - mean) / std

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    y_cat = to_categorical(y_encoded)

    return X, y_cat, encoder
