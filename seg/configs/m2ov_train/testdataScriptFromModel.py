import os

data_root = "H:/OMG-Seg/data/BraTS_MMSeg"
img_dir = os.path.join(data_root, "images", "train")
mask_dir = os.path.join(data_root, "annotations", "train")

print("Checking dataset structure:")
print(f"Image folder: {img_dir}")
print(f"Mask folder:  {mask_dir}")

# check if directories exist
if not os.path.exists(img_dir):
    print("❌ Image directory does NOT exist!")
if not os.path.exists(mask_dir):
    print("❌ Mask directory does NOT exist!")

# list a few files
if os.path.exists(img_dir):
    imgs = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png'))]
    print(f"🖼️ Found {len(imgs)} images, sample: {imgs[:3]}")
if os.path.exists(mask_dir):
    masks = [f for f in os.listdir(mask_dir) if f.lower().endswith(('.jpg', '.png'))]
    print(f"🎭 Found {len(masks)} masks, sample: {masks[:3]}")

# check if names match
if os.path.exists(img_dir) and os.path.exists(mask_dir):
    unmatched = [f for f in imgs if f not in masks]
    if unmatched:
        print(f"⚠️ {len(unmatched)} image(s) without masks, e.g.: {unmatched[:5]}")
    else:
        print("✅ All image–mask pairs match perfectly!")
