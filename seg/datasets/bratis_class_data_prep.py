import os
import csv

# Path to your dataset
# DATA_ROOT = "data/BraTS_MMSeg"
DATA_ROOT = "data/simpledata_MMSeg"
LABEL_FILE = os.path.join(DATA_ROOT, "labels.csv")

# Define modality → class mapping
CLASS_LABELS = {
    "flair": 0,
    "t1": 1,
    "t1ce": 2,
    "t2": 3
}
# CLASS_LABELS = {
#     "flair": 0,
#     # "t1": 1,
#     # "t1ce": 2,
#     # "t2": 3
# }

# Collect all image files (train + val)
image_dirs = [
    os.path.join(DATA_ROOT, "images", "train"),
    os.path.join(DATA_ROOT, "images", "val")
]

# Prepare label entries
entries = []

for img_dir in image_dirs:
    if not os.path.exists(img_dir):
        continue
    for filename in os.listdir(img_dir):
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        # Detect modality from filename
        modality = None
        for key in CLASS_LABELS.keys():
            if filename.startswith(key):
                modality = key
                break

        if modality is None:
            print(f"⚠️ Could not detect modality for {filename}, skipping.")
            continue

        label = CLASS_LABELS[modality]
        entries.append([filename, label])

print(f"✅ Found {len(entries)} labeled images.")

# Write to CSV
with open(LABEL_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "label"])
    writer.writerows(entries)

print(f"✅ Saved label file to: {LABEL_FILE}")
