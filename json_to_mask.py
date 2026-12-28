import json
import numpy as np
import cv2
import os

INPUT_DIR = r"C:\Users\Cognex1\Downloads\img_all_ok\scratchdent\toannotate"
OUTPUT_MASK_DIR = os.path.join(INPUT_DIR, "masks")

os.makedirs(OUTPUT_MASK_DIR, exist_ok=True)

for file in os.listdir(INPUT_DIR):
    if file.endswith(".json"):
        json_path = os.path.join(INPUT_DIR, file)

        with open(json_path) as f:
            data = json.load(f)

        h = data["imageHeight"]
        w = data["imageWidth"]

        mask = np.zeros((h, w), dtype=np.uint8)

        for shape in data["shapes"]:
            if shape["label"] == "scratch":
                pts = np.array(shape["points"], dtype=np.int32)
                cv2.fillPoly(mask, [pts], 255)

        out_name = file.replace(".json", ".png")
        cv2.imwrite(os.path.join(OUTPUT_MASK_DIR, out_name), mask)

print("Masks generated!")