import os, cv2, numpy as np, mediapipe as mp, glob
from pathlib import Path

TARGET_FOLDER = r"dataset\raw\ISL_CSLRT_Corpus\Videos_Sentence_Level\comb your hair"

# find all mp4 files
videos = sorted(glob.glob(os.path.join(TARGET_FOLDER, "*.mp4")))
if not videos:
    raise SystemExit("❌ No MP4 files found under: " + TARGET_FOLDER)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

for video_in in videos:
    print("\nProcessing:", video_in)
    base = Path(video_in).stem

    # Output paths
    out_vis = Path("dataset/processed/visualizations/comb your hair") / f"{base}_vis.mp4"
    out_npy = Path("dataset/keypoints/comb your hair") / f"{base}.npy"
    out_vis.parent.mkdir(parents=True, exist_ok=True)
    out_npy.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_in)
    if not cap.isOpened():
        print("❌ Cannot open:", video_in)
        continue

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    writer = cv2.VideoWriter(str(out_vis), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    kp_list = []

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)

            vis = frame.copy()

            # Draw pose + hand landmarks
            if res.pose_landmarks:
                mp_drawing.draw_landmarks(vis, res.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            if res.left_hand_landmarks:
                mp_drawing.draw_landmarks(vis, res.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            if res.right_hand_landmarks:
                mp_drawing.draw_landmarks(vis, res.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            writer.write(vis)

            # Build keypoint array
            pose = np.zeros((33, 3), np.float32)
            left = np.zeros((21, 3), np.float32)
            right = np.zeros((21, 3), np.float32)

            if res.pose_landmarks:
                for i, lm in enumerate(res.pose_landmarks.landmark):
                    if i < 33:
                        pose[i] = [lm.x, lm.y, lm.z]

            if res.left_hand_landmarks:
                for i, lm in enumerate(res.left_hand_landmarks.landmark):
                    if i < 21:
                        left[i] = [lm.x, lm.y, lm.z]

            if res.right_hand_landmarks:
                for i, lm in enumerate(res.right_hand_landmarks.landmark):
                    if i < 21:
                        right[i] = [lm.x, lm.y, lm.z]

            kp_list.append(np.concatenate([pose.flatten(), left.flatten(), right.flatten()]))

    cap.release()
    writer.release()
    np.save(out_npy, np.array(kp_list))

    print("✔ Saved vis:", out_vis)
    print("✔ Saved npy:", out_npy)

