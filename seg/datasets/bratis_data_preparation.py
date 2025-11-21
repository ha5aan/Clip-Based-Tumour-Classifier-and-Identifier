import os
import shutil
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==========================================
# CONFIG
# ==========================================
SRC_ROOT = "data/BraTSData"
DST_ROOT = "data/BraTS_MMSeg"
MODALITIES = ["flair", "t1", "t1ce", "t2"]
# SRC_ROOT = "data/simpledata"
# DST_ROOT = "data/simpledata_MMSeg"
# MODALITIES = ["flair",]
TRAIN_SPLIT = 0.8
MAX_WORKERS = 16  # number of parallel threads (adjust based on CPU cores)

# ==========================================
# CREATE TARGET FOLDERS
# ==========================================
os.makedirs(os.path.join(DST_ROOT, "images/train"), exist_ok=True)
os.makedirs(os.path.join(DST_ROOT, "images/val"), exist_ok=True)
os.makedirs(os.path.join(DST_ROOT, "annotations/train"), exist_ok=True)
os.makedirs(os.path.join(DST_ROOT, "annotations/val"), exist_ok=True)

# ==========================================
# GATHER IMAGE–MASK PAIRS
# ==========================================
image_mask_pairs = []

for modality in MODALITIES:
    # img_dir = os.path.join(SRC_ROOT, modality, "training", "tumor")
    # mask_dir = os.path.join(SRC_ROOT, modality, "training", "seg")
    img_dir = os.path.join(SRC_ROOT, "images")
    mask_dir = os.path.join(SRC_ROOT, "masks")

    if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
        print(f"⚠️ Missing directories for {modality}, skipping.")
        continue

    for img_file in sorted(os.listdir(img_dir)):
        if img_file.endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(img_dir, img_file)
            mask_file = os.path.splitext(img_file)[0] + ".png"
            mask_path = os.path.join(mask_dir, mask_file)

            if os.path.exists(mask_path):
                image_mask_pairs.append((img_path, mask_path, modality))
            else:
                print(f"⚠️ Skipping: No mask found for {img_file} in {modality}")

print(f"✅ Found {len(image_mask_pairs)} image–mask pairs total.")

# ==========================================
# TRAIN/VAL SPLIT
# ==========================================
random.shuffle(image_mask_pairs)
split_idx = int(TRAIN_SPLIT * len(image_mask_pairs))
train_pairs = image_mask_pairs[:split_idx]
val_pairs = image_mask_pairs[split_idx:]

# ==========================================
# COPY FUNCTION (RUNS IN PARALLEL)
# ==========================================
def copy_pair(pair, split):
    img, mask, modality = pair
    orig_name = os.path.splitext(os.path.basename(img))[0]
    base_name = f"{modality}_{split}_{orig_name}.png"

    dst_img = os.path.join(DST_ROOT, f"images/{split}", base_name)
    dst_mask = os.path.join(DST_ROOT, f"annotations/{split}", base_name)

    shutil.copy(img, dst_img)
    shutil.copy(mask, dst_mask)

# ==========================================
# MULTI-THREADED COPY
# ==========================================
def copy_all(pairs, split):
    print(f"🚀 Copying {len(pairs)} {split} pairs using {MAX_WORKERS} threads...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(copy_pair, p, split) for p in pairs]
        for i, _ in enumerate(as_completed(futures), start=1):
            if i % 500 == 0 or i == len(pairs):
                print(f"  ✅ {i}/{len(pairs)} files copied ({split})")

# Run threaded copies
copy_all(train_pairs, "train")
copy_all(val_pairs, "val")

print("✅ Dataset reorganized successfully at:", DST_ROOT)
