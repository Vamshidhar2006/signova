import os
import json

DATASET_DIR = "dataset/keypoints"
OUTPUT_PATH = "model/utils/label_map.json"

label_map = {}
idx = 0

for sentence in sorted(os.listdir(DATASET_DIR)):
    sentence_path = os.path.join(DATASET_DIR, sentence)
    if not os.path.isdir(sentence_path):
        continue

    label_map[idx] = sentence
    idx += 1

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(label_map, f, indent=2, ensure_ascii=False)

print("✅ label_map.json created")
print("📍 Path:", OUTPUT_PATH)
print("🔢 Total classes:", len(label_map))
