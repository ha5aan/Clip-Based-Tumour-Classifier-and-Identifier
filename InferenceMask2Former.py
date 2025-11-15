import os, sys
import cv2
import numpy as np
# Add repo root to path (adjust if needed)
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), './'))
sys.path.insert(0, repo_root)
# --- ensure pixel decoder and attention modules are registered ---
from mmengine.registry import MODELS as MMENGINE_MODELS
from mmseg.registry import MODELS as SEG_MODELS
from mmdet.models.layers.msdeformattn_pixel_decoder import MSDeformAttnPixelDecoder, MultiScaleDeformableAttention
from mmdet.models.layers.transformer.mask2former_layers import DetrTransformerDecoder, DetrTransformerDecoderLayer

# Register MSDeformAttnPixelDecoder and friends for Mask2Former
SEG_MODELS.register_module(module=MSDeformAttnPixelDecoder, name='MSDeformAttnPixelDecoder', force=True)
SEG_MODELS.register_module(module=MultiScaleDeformableAttention, name='MultiScaleDeformableAttention', force=True)
SEG_MODELS.register_module(module=DetrTransformerDecoder, name='DetrTransformerDecoder', force=True)
SEG_MODELS.register_module(module=DetrTransformerDecoderLayer, name='DetrTransformerDecoderLayer', force=True)
MMENGINE_MODELS.register_module(module=MSDeformAttnPixelDecoder, name='MSDeformAttnPixelDecoder', force=True)

# --- import and register everything needed ---
from seg.models.detectors.mask2former_bratis import Mask2FormerBraTS
from mmengine.registry import MODELS as MMENGINE_MODELS
MMENGINE_MODELS.register_module(module=Mask2FormerBraTS, name='Mask2FormerBraTS', force=True)

from mmseg.apis import init_model, inference_model
from seg.configs.m2ov_train.brats_mask2former_config import get_brats_mask2former_config
print(os.getcwd())
print("----------------------------------------------------------------")

# Load config and checkpoint
cfg = get_brats_mask2former_config()
if 'pretrained' in cfg.model:
    print("⚙️ Removing unused top-level pretrained key...")
    cfg.model.pop('pretrained')

if 'backbone' in cfg.model and 'pretrained' in cfg.model.backbone:
    print("⚙️ Removing backbone.pretrained...")
    cfg.model.backbone.pop('pretrained')

checkpoint_path = 'InferenceModel/epoch_30.pth'
cfg.test_pipeline = cfg.test_dataloader.dataset.pipeline

# Initialize model for inference
model = init_model(cfg, checkpoint_path, device='cuda:0')

# Run inference on one image
result = inference_model(model, 'testImage.jpg')

# ------------------------------------------
# ✅ Manual Visualization (since model has no show_result)
# ------------------------------------------
mask = result.pred_sem_seg.data.cpu().numpy().squeeze()
mask = (mask > 0.5).astype(np.uint8)

# Load original image
img = cv2.imread(result.metainfo['img_path'])
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ✅ Resize mask to match image dimensions
mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

# Create red overlay for tumor regions
overlay = img.copy()
overlay[mask == 1] = [255, 0, 0]

# Blend with transparency
alpha = 0.5
blended = cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)

# Save both raw and overlay results
cv2.imwrite('mask.png', mask * 255)
cv2.imwrite('overlay.png', cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

print("✅ Saved raw mask as mask.png")
print("✅ Saved overlay visualization as overlay.png")