import cv2
import numpy as np
import time
import json
import mediapipe as mp
import tensorflow as tf
from collections import deque
from pathlib import Path

# ================= CONFIG =================
SEQUENCE_LENGTH = 30          # MUST match training
CONFIDENCE_THRESHOLD = 0.70
PREDICTION_HOLD_TIME = 3.0    # seconds to hold output
FPS_ASSUMED = 10              # webcam approx
MODEL_PATH = "model/saved/signova_best.h5"
LABEL_MAP_PATH = "model/utils/label_map.json"
# ==========================================

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load label map (index -> sentence)
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)

index_to_label = {int(k): v for k, v in label_map.items()}

# MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# Frame buffer
sequence = deque(maxlen=SEQUENCE_LENGTH)

# Prediction state
last_prediction = "Waiting..."
last_pred_time = 0

# Extract EXACT SAME keypoints as training (225)
def extract_keypoints(results):
    pose = np.zeros((33, 3))
    lh = np.zeros((21, 3))
    rh = np.zeros((21, 3))

    if results.pose_landmarks:
        for i, lm in enumerate(results.pose_landmarks.landmark):
            pose[i] = [lm.x, lm.y, lm.z]

    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            lh[i] = [lm.x, lm.y, lm.z]

    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            rh[i] = [lm.x, lm.y, lm.z]

    return np.concatenate([pose.flatten(), lh.flatten(), rh.flatten()])

# Webcam
cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Draw landmarks
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # Extract keypoints
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)

        # Predict ONLY when buffer full & cooldown passed
        current_time = time.time()
        if len(sequence) == SEQUENCE_LENGTH and (current_time - last_pred_time) > PREDICTION_HOLD_TIME:
            input_data = np.expand_dims(sequence, axis=0)  # (1, 30, 225)
            probs = model.predict(input_data, verbose=0)[0]

            best_idx = np.argmax(probs)
            confidence = probs[best_idx]

            if confidence >= CONFIDENCE_THRESHOLD:
                last_prediction = index_to_label[best_idx]
            else:
                last_prediction = "Uncertain"

            last_pred_time = current_time
            sequence.clear()  # reset buffer after prediction

        # UI Overlay
        cv2.rectangle(image, (0, 0), (image.shape[1], 80), (0, 0, 0), -1)
        cv2.putText(
            image,
            f"Prediction: {last_prediction}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        cv2.imshow("SIGNOVA – Live Sentence Recognition", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
