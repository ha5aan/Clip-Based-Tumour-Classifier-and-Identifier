import os
import cv2

mask_dir = "H:/OMG-Seg/data/BraTS_MMSeg/annotations/val"

for name in os.listdir(mask_dir):
    if name.lower().endswith(".jpg"):
        p = os.path.join(mask_dir, name)
        mask = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0).astype("uint8") * 255
        newp = p.replace(".jpg", ".png")
        cv2.imwrite(newp, mask)
        print("converted:", p, "→", newp)
