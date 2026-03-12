# scripts/extract_keypoints.py
"""
Extract MediaPipe Holistic keypoints from videos and optionally save visualization videos.
Outputs:
 - dataset/keypoints/<sentence_folder>/<video_basename>.npy
 - dataset/processed/visualizations/<sentence_folder>/<video_basename>_vis.mp4  (if MAKE_VIS=True)
Configure paths below.
"""

import os
import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

# -------- CONFIG - edit if needed ----------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RAW_VIDEOS_DIR = os.path.join(PROJECT_ROOT, 'dataset', 'raw', 'ISL_CSLRT_Corpus', 'Videos_Sentence_Level')
KEYPOINTS_DIR = os.path.join(PROJECT_ROOT, 'dataset', 'keypoints')
VIS_DIR = os.path.join(PROJECT_ROOT, 'dataset', 'processed', 'visualizations')

MAKE_VIS = False        # True -> create visualization mp4s (slower, bigger)
MAX_VIDEOS = None      # Set to int to process only N videos for testing, or None for all
FRAME_SKIP = 0         # 0 => process every frame, 1 => skip every other frame, etc.

# -------- MediaPipe setup ----------
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def extract_landmarks_from_results(results):
    """Return a 1D np array of pose(33*3) + left hand(21*3) + right hand(21*3)"""
    pose = np.zeros((33,3), dtype=np.float32)
    left = np.zeros((21,3), dtype=np.float32)
    right = np.zeros((21,3), dtype=np.float32)

    if results.pose_landmarks:
        for i, lm in enumerate(results.pose_landmarks.landmark):
            if i < 33:
                pose[i] = [lm.x, lm.y, lm.z]
    if results.left_hand_landmarks:
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            if i < 21:
                left[i] = [lm.x, lm.y, lm.z]
    if results.right_hand_landmarks:
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            if i < 21:
                right[i] = [lm.x, lm.y, lm.z]

    return np.concatenate([pose.flatten(), left.flatten(), right.flatten()])  # shape ((33+21+21)*3,)

def process_single_video(video_path, save_npy_path, vis_path=None, frame_skip=0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    out_vis = None
    if vis_path:
        ensure_dir(os.path.dirname(vis_path))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_vis = cv2.VideoWriter(vis_path, fourcc, fps, (w, h))

    keypoints = []
    with mp_holistic.Holistic(static_image_mode=False,
                              min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as holistic:

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_skip and (frame_idx % (frame_skip+1) != 0):
                frame_idx += 1
                continue
            frame_idx += 1

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(img_rgb)

            if out_vis is not None:
                vis_frame = frame.copy()
                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(vis_frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
                if results.left_hand_landmarks:
                    mp_drawing.draw_landmarks(vis_frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                if results.right_hand_landmarks:
                    mp_drawing.draw_landmarks(vis_frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                out_vis.write(vis_frame)

            vec = extract_landmarks_from_results(results)
            keypoints.append(vec)

    cap.release()
    if out_vis is not None:
        out_vis.release()

    if len(keypoints) == 0:
        # If no frames produced (odd), still save empty array to avoid rerun
        np.save(save_npy_path, np.zeros((0, (33+21+21)*3), dtype=np.float32))
    else:
        np.save(save_npy_path, np.array(keypoints))

    return True

def main():
    if not os.path.isdir(RAW_VIDEOS_DIR):
        raise SystemExit(f"RAW_VIDEOS_DIR not found: {RAW_VIDEOS_DIR}")

    sentence_folders = sorted([d for d in os.listdir(RAW_VIDEOS_DIR) if os.path.isdir(os.path.join(RAW_VIDEOS_DIR, d))])
    total = 0
    for folder in sentence_folders:
        folder_path = os.path.join(RAW_VIDEOS_DIR, folder)
        video_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.mp4','.avi','.mov','.mkv'))]
        ensure_dir(os.path.join(KEYPOINTS_DIR, folder))
        if MAKE_VIS:
            ensure_dir(os.path.join(VIS_DIR, folder))

        for vf in tqdm(video_files, desc=f"Folder: {folder}", unit="file"):
            if MAX_VIDEOS and total >= MAX_VIDEOS:
                break

            video_path = os.path.join(folder_path, vf)
            base = os.path.splitext(vf)[0]
            save_npy = os.path.join(KEYPOINTS_DIR, folder, base + '.npy')
            vis_out = os.path.join(VIS_DIR, folder, base + '_vis.mp4') if MAKE_VIS else None

            if os.path.exists(save_npy):
                total += 1
                continue

            success = process_single_video(video_path, save_npy, vis_out, frame_skip=FRAME_SKIP)
            if not success:
                print("Skipped:", video_path)
            total += 1

            # avoid huge memory accumulation
    print("Done. Processed:", total, "videos.")
    print("Keypoints saved at:", KEYPOINTS_DIR)
    if MAKE_VIS:
        print("Visualizations saved at:", VIS_DIR)

if __name__ == '__main__':
    main()
