# fixed_infer_brats_mask2former_cls.py
import os, sys
from PIL import Image
import torch
import cv2
import numpy as np
import pandas as pd

# ----------------------------------------------------------
# Add repo root
# ----------------------------------------------------------
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
print(f"📂 Added repo root to path: {repo_root}")

# ----------------------------------------------------------
# Imports
# ----------------------------------------------------------
from mmengine.registry import MODELS as MMENGINE_MODELS
from mmseg.registry import MODELS as SEG_MODELS
from mmengine.runner import load_checkpoint
from mmseg.apis import inference_model
from seg.models.detectors.mask2former_bratis_classification import Mask2FormerBraTSCls
from seg.configs.m2ov_train.train_brats_mask2former_classification import get_brats_mask2former_cls_config

# ----------------------------------------------------------
# Inference settings
# ----------------------------------------------------------
checkpoint_path = "H:/OMG-Seg/InferenceModel/best_mIoU_epoch_20.pth"
test_path = "flair_train_TUMOR_00000_59.jpg"  # file or folder
output_dir = "H:/OMG-Seg/predictions_combined/"
os.makedirs(output_dir, exist_ok=True)

# ----------------------------------------------------------
# Load model config
# ----------------------------------------------------------
cfg = get_brats_mask2former_cls_config()

# keep clip_model_name / clip_pretrained in cfg (do not remove)
# only remove 'pretrained' keys inside backbone if present:
if "backbone" in cfg.model:
    cfg.model.backbone.pop("pretrained", None)

# ensure correct num classes
cfg.model.decode_head.num_classes = 2

# ----------------------------------------------------------
# Build & load model
# ----------------------------------------------------------
print("🔧 Building Mask2FormerBraTSCls ...")
model = SEG_MODELS.build(cfg.model)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
checkpoint = load_checkpoint(model, checkpoint_path, map_location=device)
print(f"✅ Loaded checkpoint: {checkpoint_path}")

model.cfg = cfg
model.to(device)
model.eval()

# Ensure test pipeline exists (use same resizing + packing as training)
if not hasattr(cfg, "test_pipeline") or cfg.test_pipeline is None:
    cfg.test_pipeline = [
        dict(type='LoadImageFromFile'),
        dict(type='Resize', scale=(256, 256), keep_ratio=False),
        dict(type='PackSegInputs')
    ]
model.cfg = cfg

print(f"✅ Model ready on {device}")

# ----------------------------------------------------------
# Prepare image list
# ----------------------------------------------------------
if os.path.isfile(test_path):
    image_list = [os.path.basename(test_path)]
    base_dir = os.path.dirname(test_path)
else:
    image_list = [f for f in os.listdir(test_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    base_dir = test_path

results_summary = []

# helper: convert model.pred_sem_seg to binary mask
def semseg_to_binary_mask(pred):
    """
    Accept several formats:
      - single-channel label map (H,W) with {0,1}
      - single-channel logits (H,W) -> treat >0 as positive
      - multi-channel logits (C,H,W) -> argmax over channel (if C>1), then ==1
      - torch.Tensor or numpy arrays
    Returns a numpy array uint8 mask (H,W) with 0/1
    """
    if isinstance(pred, torch.Tensor):
        arr = pred.detach().cpu().numpy()
    else:
        arr = np.asarray(pred)

    # 2D label map provided (H,W)
    if arr.ndim == 2:
        # likely already a label map
        if arr.max() > 1:
            # if labels are [0,255] or grayscale, threshold at >0
            mask = (arr > 0).astype(np.uint8)
        else:
            mask = (arr == 1).astype(np.uint8)
        return mask

    # 3D: (C,H,W) or (1,H,W)
    if arr.ndim == 3:
        c = arr.shape[0]
        if c == 1:
            # logits or probabilities (1,H,W)
            return (arr[0] > 0.5).astype(np.uint8)
        else:
            # multi-channel -> class predictions: take argmax channel
            labels = np.argmax(arr, axis=0)
            return (labels == 1).astype(np.uint8)

    # fallback: threshold anything positive
    flat = arr
    return (flat > 0).astype(np.uint8)

# ----------------------------------------------------------
# Inference loop
# ----------------------------------------------------------
for img_name in image_list:
    img_path = os.path.join(base_dir, img_name)
    print(f"\n🖼️ Processing {img_name} ...")

    # ---------------- Segmentation ----------------
    with torch.no_grad():
        result = inference_model(model, img_path)

    # result.pred_sem_seg is a PixelData-like object; try to get .data first
    try:
        sem = result.pred_sem_seg.data
    except Exception:
        sem = result.pred_sem_seg

    seg_pred = sem.squeeze()  # may be Tensor or numpy
    seg_mask = semseg_to_binary_mask(seg_pred)

    print("Segmentation: pred shape ->", getattr(seg_pred, "shape", None), " mask unique:", np.unique(seg_mask))

    # ---------------- Prepare overlay ----------------
    orig_img = cv2.imread(img_path)
    if orig_img is None:
        print(f"❌ Could not load image for overlay: {img_path}")
        continue
    orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)

    seg_mask_resized = cv2.resize(seg_mask, (orig_img.shape[1], orig_img.shape[0]), interpolation=cv2.INTER_NEAREST)
    overlay = orig_img.copy()
    overlay[seg_mask_resized > 0] = [255, 0, 0]  # red

    blended = cv2.addWeighted(orig_img, 0.7, overlay, 0.3, 0)

    # ---------------- Classification (CLIP-based) ----------------
    cls_label = None
    cls_probs = None

    # if model has CLIP text prototypes, use CLIP encode path (same as training)
    if hasattr(model, "clip_model") and hasattr(model, "text_features") and model.text_features is not None:
        # Use clip_preprocess transform if available (returns normalized tensor for CLIP)
        if hasattr(model, "clip_preprocess") and model.clip_preprocess is not None:
            pil = Image.open(img_path).convert("RGB")
            imgs_clip = model.clip_preprocess(pil).unsqueeze(0).to(device)  # [1,3,224,224] typically
        else:
            # fallback: make basic tensor normalized to CLIP stats (0..1 then mean/std)
            img_bgr = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (224, 224)).astype(np.float32) / 255.0
            clip_mean = np.array([0.48145466, 0.4578275, 0.40821073])
            clip_std = np.array([0.26862954, 0.26130258, 0.27577711])
            img_norm = (img_resized - clip_mean) / clip_std
            imgs_clip = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

        with torch.no_grad():
            img_emb = model.clip_model.encode_image(imgs_clip)  # [1, D]
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            logits = 100.0 * (img_emb @ model.text_features.T)  # [1, num_classes]
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            cls_label = int(np.argmax(probs))
            cls_probs = probs.tolist()
            print(f"🧩 Classification → class={cls_label}, probs={probs}")
    else:
        # As a fallback: if model has a classification_head expecting extracted features,
        # attempt to extract features using the model's extract_feat (expecting a normalized tensor).
        if hasattr(model, "classification_head") and model.classification_head is not None:
            print("⚠️ Model has classification_head but no CLIP prototypes; attempting fallback (may be incorrect).")
            # Try to use clip_preprocess then extract_feat (this may or may not match training exactly)
            if hasattr(model, "clip_preprocess") and model.clip_preprocess is not None:
                pil = Image.open(img_path).convert("RGB")
                imgs_clip = model.clip_preprocess(pil).unsqueeze(0).to(device)
                with torch.no_grad():
                    feats = model.extract_feat(imgs_clip)
                    # pick last feature map if list
                    if isinstance(feats, (list, tuple)):
                        feats = feats[-1]
                    logits = model.classification_head(feats)
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                    cls_label = int(np.argmax(probs))
                    cls_probs = probs.tolist()
                    print(f"🧩 (fallback) Classification → class={cls_label}, probs={probs}")

    # ---------------- Save outputs ----------------
    mask_path = os.path.join(output_dir, f"{os.path.splitext(img_name)[0]}_mask.png")
    overlay_path = os.path.join(output_dir, f"{os.path.splitext(img_name)[0]}_overlay_class_{cls_label}.png")

    # write mask as 0/255
    cv2.imwrite(mask_path, seg_mask_resized * 255)
    cv2.imwrite(overlay_path, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

    print(f"✅ Saved overlay: {overlay_path}")
    print(f"✅ Saved mask: {mask_path}")

    results_summary.append({
        "image": img_name,
        "class": cls_label,
        "probs": cls_probs
    })

# ----------------------------------------------------------
# Save summary CSV
# ----------------------------------------------------------
csv_path = os.path.join(output_dir, "classification_summary.csv")
pd.DataFrame(results_summary).to_csv(csv_path, index=False)
print(f"\n📄 Saved summary CSV → {csv_path}")
