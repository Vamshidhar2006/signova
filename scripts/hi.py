import os
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

# =========================
# CONFIG — EDIT ONLY IF NEEDED
# =========================

VIDEO_PATH = r"dataset/raw/ISL_CSLRT_Corpus/Videos_Sentence_Level/do not hurt me/hurt me (3).MP4"

OUT_VIS_PATH = r"dataset/processed/visualizations/do_not_hurt_me/hurt_me_3_vis.mp4"
OUT_NPY_PATH = r"dataset/keypoints/do_not_hurt_me/hurt_me_3.npy"

# =========================
# CHECK VIDEO
# =========================

if not os.path.exists(VIDEO_PATH):
    raise SystemExit(f"❌ Video not found: {VIDEO_PATH}")

Path(OUT_VIS_PATH).parent.mkdir(parents=True, exist_ok=True)
Path(OUT_NPY_PATH).parent.mkdir(parents=True, exist_ok=True)

# =========================
# MEDIAPIPE SETUP
# =========================

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise SystemExit("❌ Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS) or 25
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT_VIS_PATH, fourcc, fps, (w, h))

keypoints_all = []

# =========================
# PROCESS VIDEO
# =========================

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image_rgb)

        vis = frame.copy()

        # Draw landmarks
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                vis, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS
            )

        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                vis, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
            )

        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                vis, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
            )

        # Show live video
        cv2.imshow("Keypoint Visualization", vis)

        # Save visualization
        writer.write(vis)

        # ===== Extract keypoints =====
        pose = np.zeros((33, 3), dtype=np.float32)
        lh = np.zeros((21, 3), dtype=np.float32)
        rh = np.zeros((21, 3), dtype=np.float32)

        if results.pose_landmarks:
            for i, lm in enumerate(results.pose_landmarks.landmark[:33]):
                pose[i] = [lm.x, lm.y, lm.z]

        if results.left_hand_landmarks:
            for i, lm in enumerate(results.left_hand_landmarks.landmark[:21]):
                lh[i] = [lm.x, lm.y, lm.z]

        if results.right_hand_landmarks:
            for i, lm in enumerate(results.right_hand_landmarks.landmark[:21]):
                rh[i] = [lm.x, lm.y, lm.z]

        keypoints_all.append(
            np.concatenate([pose.flatten(), lh.flatten(), rh.flatten()])
        )

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# =========================
# CLEANUP
# =========================

cap.release()
writer.release()
cv2.destroyAllWindows()

np.save(OUT_NPY_PATH, np.array(keypoints_all))

print("✅ DONE")
print("🎥 Visualization saved to:", OUT_VIS_PATH)
print("🧠 Keypoints saved to:", OUT_NPY_PATH)
print("📐 Keypoint shape:", np.array(keypoints_all).shape)
