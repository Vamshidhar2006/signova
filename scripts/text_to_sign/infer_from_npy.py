import os
import json
import numpy as np

DATASET_DIR = "dataset/keypoints"

def build_label_map():
    """
    Scans dataset/keypoints/
    Returns: {label: [list of .npy paths]}
    """
    label_map = {}

    for label in os.listdir(DATASET_DIR):
        label_path = os.path.join(DATASET_DIR, label)

        if not os.path.isdir(label_path):
            continue

        npy_files = [
            os.path.join(label_path, f)
            for f in os.listdir(label_path)
            if f.endswith(".npy")
        ]

        if npy_files:
            label_map[label] = npy_files

    return label_map


def save_label_map(label_map, out_path):
    with open(out_path, "w") as f:
        json.dump(label_map, f, indent=2)


if __name__ == "__main__":
    label_map = build_label_map()
    save_label_map(label_map, "scripts/text_to_sign/label_map.json")

    print("Labels found:", len(label_map))
    for k in list(label_map.keys())[:5]:
        print("-", k)
