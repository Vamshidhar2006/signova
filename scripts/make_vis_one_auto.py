import os
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

VIDEO_PATH = r"dataset/raw/ISL_CSLRT_Corpus/Videos_Sentence_Level/do not hurt me/hurt me (2).MP4"

if not os.path.exists(VIDEO_PATH):
    raise SystemExit(f"❌ Video not found: {VIDEO_PATH}")

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

out_vis = Path("dataset/processed/visualizations/do not hurt me/hurt_me_2_vis.mp4")
out_npy = Path("dataset/keypoints/do not hurt me/hurt_me_2.npy")
out_vis.parent.mkdir(parents=True, exist_ok=True)
out_npy.parent.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise SystemExit("❌ Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS) or 25
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter(
    str(out_vis),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h),
)

kp_list = []

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = holistic.process(rgb)
        vis = frame.copy()

        if res.pose_landmarks:
            mp_drawing.draw_landmarks(vis, res.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        if res.left_hand_landmarks:
            mp_drawing.draw_landmarks(vis, res.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        if res.right_hand_landmarks:
            mp_drawing.draw_landmarks(vis, res.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        writer.write(vis)

        pose = np.zeros((33, 3), np.float32)
        left = np.zeros((21, 3), np.float32)
        right = np.zeros((21, 3), np.float32)

        if res.pose_landmarks:
            for i, lm in enumerate(res.pose_landmarks.landmark):
                pose[i] = [lm.x, lm.y, lm.z]
        if res.left_hand_landmarks:
            for i, lm in enumerate(res.left_hand_landmarks.landmark):
                left[i] = [lm.x, lm.y, lm.z]
        if res.right_hand_landmarks:
            for i, lm in enumerate(res.right_hand_landmarks.landmark):
                right[i] = [lm.x, lm.y, lm.z]

        kp_list.append(np.concatenate([pose.flatten(), left.flatten(), right.flatten()]))

cap.release()
writer.release()

np.save(out_npy, np.array(kp_list))
print("✔ Saved video with keypoints:", out_vis)
print("✔ Saved keypoints array:", out_npy)
