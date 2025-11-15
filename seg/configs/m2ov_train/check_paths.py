import os

data_root = r"H:/OMG-Seg/data/BraTS_MMSeg/"
img_train = os.path.join(data_root, "images/train")
ann_train = os.path.join(data_root, "annotations/train")

print("Current working directory:", os.getcwd())
print("Looking for:")
print("  Images:", img_train)
print("  Masks :", ann_train)

if not os.path.exists(img_train):
    print("❌ Image folder does NOT exist.")
else:
    imgs = [f for f in os.listdir(img_train) if f.endswith(".jpg") ]
    print(f"✅ Found {len(imgs)} images.")

if not os.path.exists(ann_train):
    print("❌ Mask folder does NOT exist.")
else:
    anns = [f for f in os.listdir(ann_train) if f.endswith(".jpg")]
    print(f"✅ Found {len(anns)} masks.")
