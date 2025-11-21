import os
import random
import shutil
import csv

# ================================
# CONFIG — CHANGE ONLY THESE PATHS
# ================================
ROOT = r"H:\OMG-Seg\data\BraTS_MMSeg"                 # original full dataset
OUT = r"H:\OMG-Seg\data\BraTS_MMSeg_SAMPLED"         # output dataset

TRAIN_PER_MODALITY = 10000                           # 40k total
VAL_PER_MODALITY = 2500                              # 10k total

MODALITY_LABELS = {
    "flair": 0,
    "t1": 1,
    "t1ce": 2,
    "t2": 3,
}

# ================================
# HELPERS
# ================================
def detect_modality(fname: str):
    """Correctly handle t1ce before t1, and return modality name."""
    fn = fname.lower()
    if fn.startswith("t1ce_"): return "t1ce"
    if fn.startswith("t1_"):   return "t1"
    if fn.startswith("flair_"): return "flair"
    if fn.startswith("t2_"):    return "t2"
    return None


def ensure(path):
    if not os.path.exists(path):
        os.makedirs(path)


# ================================
# MAIN SAMPLING LOGIC
# ================================
def sample_split(split, amount):
    """
    split = 'train' or 'val'
    amount = number of samples per modality
    """
    print(f"\n🚀 Sampling {amount} *per modality* from {split}...")

    src_img_dir = os.path.join(ROOT, "images", split)
    src_mask_dir = os.path.join(ROOT, "annotations", split)

    # output dirs
    out_img = os.path.join(OUT, "images", split)
    out_mask = os.path.join(OUT, "annotations", split)
    ensure(out_img)
    ensure(out_mask)

    # collect images
    all_imgs = [f for f in os.listdir(src_img_dir)
                if f.lower().endswith((".jpg", ".png"))]

    # bucket per modality
    buckets = {m: [] for m in MODALITY_LABELS.keys()}

    for f in all_imgs:
        mod = detect_modality(f)
        if mod is None:
            continue

        mask_path = os.path.join(src_mask_dir, f.replace(".jpg", ".png"))
        if not os.path.exists(mask_path):
            continue  # only accept files WITH masks

        buckets[mod].append(f)

    # log
    for m, lst in buckets.items():
        print(f"🔍 {split} → Found {len(lst):,} valid {m} images")

    # sample
    final_paths = []

    for mod, lst in buckets.items():
        if len(lst) < amount:
            raise ValueError(f"❌ Not enough {mod} in {split}: {len(lst)} found")

        chosen = random.sample(lst, amount)
        print(f"📦 Sampling {amount} for {mod} ({split})")

        for fname in chosen:
            # copy img
            shutil.copy(os.path.join(src_img_dir, fname),
                        os.path.join(out_img, fname))

            # copy mask
            shutil.copy(os.path.join(src_mask_dir, fname.replace(".jpg", ".png")),
                        os.path.join(out_mask, fname.replace(".jpg", ".png")))

            final_paths.append(fname)

    print(f"✅ Done sampling {split}. Total {len(final_paths):,} files.")
    return final_paths


# ================================
# CSV CREATION
# ================================
def create_csv(all_filenames):
    csv_path = os.path.join(OUT, "labels.csv")
    rows = []

    print("\n📝 Creating labels.csv ...")

    for fname in sorted(all_filenames):
        mod = detect_modality(fname)
        if mod is None:
            print("⚠ Skipped:", fname)
            continue

        label = MODALITY_LABELS[mod]
        rows.append([fname, label])

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(rows)

    print(f"✅ labels.csv written ({len(rows)} rows)")


# ================================
# RUN EVERYTHING
# ================================
if __name__ == "__main__":
    print("\n🔥 STARTING FULL DATASET SAMPLING PROCESS")

    # training: 40k
    train_files = sample_split("train", TRAIN_PER_MODALITY)

    # validation: 10k
    val_files = sample_split("val", VAL_PER_MODALITY)

    # CSV for both
    create_csv(train_files + val_files)

    print("\n🎉 DONE! Your balanced 40k train + 10k val dataset is ready!")
