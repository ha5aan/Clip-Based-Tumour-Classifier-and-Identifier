import cv2
import numpy as np
import os

def create_mask_from_yolo(image_path, txt_path, output_path):
    """
    Creates a binary mask (segmentation) from YOLO-format annotation.
    Supports both bounding boxes and polygon coordinates.
    """

    # ---- Load image to get size ----
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"❌ Image not found: {image_path}")
    h, w = img.shape[:2]

    # ---- Load annotation file ----
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"❌ Annotation file not found: {txt_path}")

    with open(txt_path, "r") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    # ---- Create empty mask ----
    mask = np.zeros((h, w), dtype=np.uint8)

    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue

        cls = int(parts[0])
        coords = list(map(float, parts[1:]))

        # Detect format
        if len(coords) == 4:
            # Bounding box mode
            x_c, y_c, bw, bh = coords
            x_center, y_center = int(x_c * w), int(y_c * h)
            box_w, box_h = int(bw * w), int(bh * h)

            x1 = max(0, int(x_center - box_w / 2))
            y1 = max(0, int(y_center - box_h / 2))
            x2 = min(w - 1, int(x_center + box_w / 2))
            y2 = min(h - 1, int(y_center + box_h / 2))

            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

        else:
            # Polygon mode (segmentation)
            pts = np.array(coords).reshape(-1, 2)
            pts[:, 0] *= w  # scale x
            pts[:, 1] *= h  # scale y
            pts = pts.astype(np.int32)
            cv2.fillPoly(mask, [pts], 255)

    cv2.imwrite(output_path, mask)
    print(f"✅ Saved mask: {output_path} ({mask.shape[1]}x{mask.shape[0]})")

# --------------------------------------------------
# Example usage
# --------------------------------------------------
if __name__ == "__main__":
    image_path = "gg (1).jpg"
    txt_path = "gg (1).txt"
    output_path = "gg (1)_mask.png"

    create_mask_from_yolo(image_path, txt_path, output_path)
