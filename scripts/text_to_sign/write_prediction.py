import json
import random

LABEL_MAP_PATH = "scripts/text_to_sign/label_map.json"

def pick_random_sign():
    with open(LABEL_MAP_PATH, "r") as f:
        label_map = json.load(f)

    label = random.choice(list(label_map.keys()))
    return label


if __name__ == "__main__":
    sign = pick_random_sign()

    with open("pred.txt", "w") as f:
        f.write(sign)

    print("Predicted sign written:", sign)
