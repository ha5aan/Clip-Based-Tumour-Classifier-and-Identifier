import os
import csv

ROOT = r"H:\OMG-Seg\data\BraTS_MMSeg_SAMPLED"

IMG_DIR = os.path.join(ROOT, "images")
MASK_DIR = os.path.join(ROOT, "annotations")
CSV_PATH = os.path.join(ROOT, "labels.csv")

def list_all_files(path, exts):
    files = []
    for split in ["train", "val"]:
        folder = os.path.join(path, split)
        if os.path.exists(folder):
            for f in os.listdir(folder):
                if f.lower().endswith(exts):
                    files.append(f)
    return files

print("\n==============================")
print("🔍 Checking Dataset Integrity")
print("==============================\n")

# 1. Load images & masks
images = list_all_files(IMG_DIR, (".jpg", ".png"))
masks  = list_all_files(MASK_DIR, (".png",))

print(f"📸 Total Images: {len(images):,}")
print(f"🎭 Total Masks:  {len(masks):,}")

# 2. Load CSV
csv_rows = []
if os.path.exists(CSV_PATH):
    with open(CSV_PATH) as f:
        reader = csv.DictReader(f)
        for row in reader:
            csv_rows.append(row["filename"])

print(f"📄 CSV rows: {len(csv_rows):,}")

# 3. Compare
images_set = set(images)
masks_set = set([m.replace(".png", ".jpg") for m in masks])  # matching format
csv_set = set(csv_rows)

missing_masks = sorted(list(images_set - masks_set))
csv_not_in_images = sorted(list(csv_set - images_set))

print("\n==============================")
print("📊 SUMMARY")
print("==============================")

print(f"❗ Images WITHOUT masks: {len(missing_masks):,}")
print(f"❗ CSV rows NOT in images: {len(csv_not_in_images):,}")

if csv_not_in_images:
    print(f"\n⚠ Example CSV entries with no images: {csv_not_in_images[:10]}")

print("\n✅ Done. Use the above to fix your dataset.")
