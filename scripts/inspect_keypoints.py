import numpy as np
import os

# CHANGE THIS PATH ONLY
FILE_PATH = r"dataset/keypoints/are you free today/free.npy"

data = np.load(FILE_PATH, allow_pickle=True)

print("Loaded from:", FILE_PATH)
print("Type:", type(data))
print("Shape:", data.shape)
print("Dtype:", data.dtype)

print("\n--- Inspect first frame ---")
print("data[0] type:", type(data[0]))

try:
    print("data[0] shape:", data[0].shape)
except:
    print("data[0] has no shape")

print("\n--- Sample values ---")
print(data[0][:5])
