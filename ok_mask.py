import os
import cv2
import numpy as np

OK_DIR = r"C:\Users\Cognex1\Downloads\img_all_ok\img_ok"
MASK_DIR = r"C:\Users\Cognex1\Downloads\img_all_ok\img_ok\masks"

os.makedirs(MASK_DIR, exist_ok=True)

for file in os.listdir(OK_DIR):
    if file.endswith((".bmp", ".png", ".jpg")):
        mask = np.zeros((370, 370), dtype=np.uint8)

        out_path = os.path.join(MASK_DIR, file.replace(".bmp", ".png"))
        cv2.imwrite(out_path, mask)

print("Empty masks created!")