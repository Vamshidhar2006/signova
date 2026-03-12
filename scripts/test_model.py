# scripts/test_video_read.py
import cv2, os
p = r"dataset/raw/ISL_CSLRT_Corpus/Videos_Sentence_Level/you are bad/bad.mp4"
# change p to any path from your dataset that you want to test

cap = cv2.VideoCapture(p)
ok, frame = cap.read()
print("Opened:", ok)
if ok:
    print("Frame shape:", frame.shape)
else:
    print("Cannot read frame. Try different file or re-extract.")
cap.release()
