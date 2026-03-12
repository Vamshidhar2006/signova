import cv2, os
VIDEO_PATH = r"C:\Users\vamsh\OneDrive\Desktop\SIGNOVA\dataset\raw\ISL_CSLRT_Corpus\Videos_Sentence_Level\are you free today\are you free today (2).mp4"
print("Testing video:", VIDEO_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)
ok, frame = cap.read()
cap.release()
print("Opened:", ok)
if ok:
    try:
        print("Frame shape:", frame.shape)
    except Exception as e:
        print("Opened but could not inspect frame shape:", e)
else:
    print("Cannot read frame. Try a different file path or re-extract that video.")
