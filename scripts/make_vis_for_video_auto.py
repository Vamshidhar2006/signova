# auto-create script: scripts/make_vis_for_video_auto.py
import os, glob, cv2, numpy as np, mediapipe as mp, time
from pathlib import Path

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

SRC_GLOB = r"dataset\\raw\\ISL_CSLRT_Corpus\\Videos_Sentence_Level\\**\\*.mp4"
candidates = sorted(glob.glob(SRC_GLOB, recursive=True))
if not candidates:
    raise SystemExit("No mp4 found under dataset/raw/ISL_CSLRT_Corpus/Videos_Sentence_Level")
video_in = candidates[0]
rel = os.path.relpath(video_in, start=os.path.join("dataset","raw","ISL_CSLRT_Corpus","Videos_Sentence_Level"))
sentence = rel.split(os.sep)[0]
base = os.path.splitext(os.path.basename(video_in))[0]
out_vis = os.path.join("dataset","processed","visualizations", sentence, base + "_vis.mp4")
out_npy = os.path.join("dataset","keypoints", sentence, base + ".npy")
os.makedirs(os.path.dirname(out_vis), exist_ok=True)
os.makedirs(os.path.dirname(out_npy), exist_ok=True)

print("Processing:", video_in)
cap = cv2.VideoCapture(video_in)
if not cap.isOpened():
    raise SystemExit("Cannot open video: " + video_in)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(out_vis, fourcc, fps, (w,h))

kp_list = []
start = time.time()
with mp_holistic.Holistic(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(img_rgb)

        vis = frame.copy()
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(vis, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(vis, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(vis, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        out.write(vis)

        # build keypoint vector
        pose = np.zeros((33,3), np.float32)
        left = np.zeros((21,3), np.float32)
        right = np.zeros((21,3), np.float32)
        if results.pose_landmarks:
            for i,lm in enumerate(results.pose_landmarks.landmark):
                if i<33: pose[i]=[lm.x,lm.y,lm.z]
        if results.left_hand_landmarks:
            for i,lm in enumerate(results.left_hand_landmarks.landmark):
                if i<21: left[i]=[lm.x,lm.y,lm.z]
        if results.right_hand_landmarks:
            for i,lm in enumerate(results.right_hand_landmarks.landmark):
                if i<21: right[i]=[lm.x,lm.y,lm.z]
        kp_list.append(np.concatenate([pose.flatten(), left.flatten(), right.flatten()]))

cap.release()
out.release()
if kp_list:
    np.save(out_npy, np.array(kp_list))
elapsed = time.time()-start
print(f"Saved visualization: {out_vis}")
print(f"Saved keypoints: {out_npy}")
print(f"Frames processed: {len(kp_list)}  Time: {elapsed:.1f}s")
