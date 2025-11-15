import os
import sys

# ✅ Add OMG-Seg root to Python path dynamically
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../'))
sys.path.insert(0, repo_root)

# ==========================================
# ✅ Robust transform import for any MMSeg version
# ==========================================
import importlib
from mmengine.registry import TRANSFORMS as MMENGINE_TRANSFORMS

def safe_import_transform(module_paths, class_names):
    """Try multiple possible import paths until one works."""
    for module_path in module_paths:
        try:
            mod = importlib.import_module(module_path)
            found = {}
            for cls_name in class_names:
                if hasattr(mod, cls_name):
                    found[cls_name] = getattr(mod, cls_name)
            if found:
                return found
        except ImportError:
            continue
    raise ImportError(f"❌ None of these paths contained {class_names}: {module_paths}")

# Try all known MMSeg transform locations
transform_sources = [
    "mmseg.datasets.transforms",            # v1.3+
    "mmseg.datasets.transforms.loading",    # v1.2
    "mmseg.datasets.pipelines",             # legacy
]

needed_classes = ["LoadImageFromFile", "LoadAnnotations", "Resize", "RandomFlip", "PackSegInputs"]

found_transforms = safe_import_transform(transform_sources, needed_classes)

# Dynamically register them to MMEngine registry
for name, cls in found_transforms.items():
    MMENGINE_TRANSFORMS.register_module(module=cls, name=name, force=True)

print("✅ Registered dataset transforms:", list(found_transforms.keys()))


# ==========================================
# ✅ Register IoUMetric globally
# ==========================================
try:
    # For newer MMSeg (>=1.2)
    from mmseg.evaluation.metrics.iou_metric import IoUMetric
except ImportError:
    # For older versions (<=1.1)
    from mmseg.evaluation import IoUMetric

from mmengine.registry import METRICS as MMENGINE_METRICS
MMENGINE_METRICS.register_module(module=IoUMetric, name='IoUMetric', force=True)

print("✅ Registered metric:", 'IoUMetric' in MMENGINE_METRICS.module_dict)


# ✅ Imports for MMDet 3.3.0 components
from mmdet.models.layers.msdeformattn_pixel_decoder import MSDeformAttnPixelDecoder, MultiScaleDeformableAttention
from mmdet.models.layers.transformer.mask2former_layers import DetrTransformerDecoder, DetrTransformerDecoderLayer
from mmengine.registry import MODELS as MMENGINE_MODELS

# ✅ Register pixel decoder + transformer layers into MMSeg registry
from mmseg.registry import MODELS as SEG_MODELS
SEG_MODELS.register_module(module=MSDeformAttnPixelDecoder, name='MSDeformAttnPixelDecoder', force=True)
SEG_MODELS.register_module(module=DetrTransformerDecoder, name='DetrTransformerDecoder', force=True)
SEG_MODELS.register_module(module=DetrTransformerDecoderLayer, name='DetrTransformerDecoderLayer', force=True)
SEG_MODELS.register_module(module=MultiScaleDeformableAttention, name='MultiScaleDeformableAttention', force=True)
from mmseg.models.decode_heads import Mask2FormerHead
MMENGINE_MODELS.register_module(module=Mask2FormerHead, name='Mask2FormerHead', force=True)
from mmdet.models.layers.msdeformattn_pixel_decoder import MSDeformAttnPixelDecoder
MMENGINE_MODELS.register_module(module=MSDeformAttnPixelDecoder, name='MSDeformAttnPixelDecoder', force=True)
# ✅ Register loss functions globally
from mmseg.models.losses import CrossEntropyLoss, DiceLoss

MMENGINE_MODELS.register_module(module=CrossEntropyLoss, name='CrossEntropyLoss', force=True)
MMENGINE_MODELS.register_module(module=DiceLoss, name='DiceLoss', force=True)
# ==========================================
# ✅ Register MaskHungarianAssigner safely (MMDet 3.x compatible)
# ==========================================
from mmengine.registry import TASK_UTILS

assigner_cls = None

try:
    # MMDet <= 3.3
    from mmdet.models.task_modules.assigners.mask_hungarian_assigner import MaskHungarianAssigner
    assigner_cls = MaskHungarianAssigner
    print("✅ Found MaskHungarianAssigner (old path)")
except ImportError:
    try:
        # MMDet >= 3.4 – unified HungarianAssigner now supports masks too
        from mmdet.models.task_modules.assigners.hungarian_assigner import HungarianAssigner
        assigner_cls = HungarianAssigner
        print("✅ Found HungarianAssigner (new path, MMDet>=3.4)")
    except ImportError:
        print("❌ Could not find MaskHungarianAssigner or HungarianAssigner — please check MMDet installation")

if assigner_cls is not None:
    TASK_UTILS.register_module(module=assigner_cls, name='MaskHungarianAssigner', force=True)
    print(f"✅ Registered {assigner_cls.__name__} as MaskHungarianAssigner in TASK_UTILS")


# ✅ Import your custom model AFTER setting up paths
from seg.models.detectors.mask2former_bratis import Mask2FormerBraTS

# ✅ Register important modules globally
from mmseg.models import SegDataPreProcessor
from mmseg.models.backbones import ResNet

MMENGINE_MODELS.register_module(module=Mask2FormerBraTS, name='Mask2FormerBraTS', force=True)
MMENGINE_MODELS.register_module(module=SegDataPreProcessor, name='SegDataPreProcessor', force=True)
MMENGINE_MODELS.register_module(module=ResNet, name='ResNet', force=True)  # 🧩 NEW FIX
from mmseg.datasets import BaseSegDataset
from mmengine.registry import DATASETS as MMENGINE_DATASETS
# ✅ Other imports
from mmdet.registry import MODELS
from mmseg.models import build_segmentor
from mmseg.registry import DATASETS
from mmengine.runner import Runner
from mmengine.registry import init_default_scope
from mmseg.datasets import BaseSegDataset
from brats_mask2former_config import get_brats_mask2former_config
from mmdet.registry import MODELS as DET_MODELS

print('MMDet has:', 'Mask2FormerBraTS' in DET_MODELS.module_dict)
print('MMSeg has:', 'Mask2FormerBraTS' in SEG_MODELS.module_dict)
print('MMEngine has:', 'Mask2FormerBraTS' in MMENGINE_MODELS.module_dict)
print('MMEngine has SegDataPreProcessor:', 'SegDataPreProcessor' in MMENGINE_MODELS.module_dict)
print('MMEngine has ResNet:', 'ResNet' in MMENGINE_MODELS.module_dict)


# ============================================================
# 🧩 Fix: Register assigner, sampler, and cost functions (universal compatibility)
# ============================================================
from mmdet.models.task_modules.assigners import HungarianAssigner
from mmdet.models.task_modules.samplers import MaskPseudoSampler
from mmengine.registry import TASK_UTILS as MMENGINE_TASK_UTILS

# Try to import cost modules from all known locations
try:
    # ✅ Newer MMDet (>=3.2)
    from mmdet.models.task_modules.costs import (
        ClassificationCost, DiceCost, CrossEntropyLossCost
    )
    print("✅ Imported costs from mmdet.models.task_modules.costs (new path)")
except ImportError:
    
    try:
        # ✅ Slightly older MMDet (~3.1)
        from mmdet.models.task_modules.assigners.hungarian_assigner import (
            ClassificationCost, DiceCost, CrossEntropyLossCost
        )
        print("✅ Imported costs from hungarian_assigner (legacy path)")
    except ImportError:
        # ✅ Fallback for very old MMDet (<3.0) — define minimal cost stubs manually
        print("⚠️ Could not import cost classes — defining minimal fallback versions")

        import torch
        import torch.nn.functional as F

        class ClassificationCost:
            """Safe classification cost with label validation."""
            def __init__(self, weight=1.0):
                self.weight = weight

            def __call__(self, pred_instances, gt_instances, **kwargs):
                pred_logits = getattr(pred_instances, "scores", None)
                if pred_logits is None:
                    pred_logits = getattr(pred_instances, "cls_logits", None)
                if pred_logits is None:
                    pred_logits = pred_instances

                gt_labels = getattr(gt_instances, "labels", None)
                if gt_labels is None or len(gt_labels) == 0:
                    return torch.zeros((pred_logits.size(0), 0), device=pred_logits.device)

                num_classes = pred_logits.shape[-1]
                gt_labels = gt_labels.long()

                # 🧤 Fix invalid labels
                invalid_mask = (gt_labels < 0) | (gt_labels >= num_classes)
                gt_labels[invalid_mask] = 0  # default to background

                pred_probs = pred_logits.softmax(-1)
                cost = -pred_probs[:, gt_labels]
                return torch.nan_to_num(cost, nan=0.0, posinf=1e3, neginf=1e3) * self.weight




        class DiceCost:
            """Dice cost between predicted and GT masks (pairwise version)."""
            def __init__(self, weight=1.0, eps=1e-5):
                self.weight = weight
                self.eps = eps

            def __call__(self, pred_instances, gt_instances, **kwargs):
                """
                Args:
                    pred_instances: has .masks [num_queries, H, W]
                    gt_instances: has .masks [num_gt, H, W]
                Returns:
                    Tensor of shape [num_queries, num_gt]
                """
                pred_masks = getattr(pred_instances, "masks", pred_instances)
                gt_masks = getattr(gt_instances, "masks", gt_instances)
                pred_masks = pred_masks.float().sigmoid()  # ensure in [0,1]
                gt_masks = gt_masks.float()

                num_queries = pred_masks.shape[0]
                num_gt = gt_masks.shape[0]

                # Flatten spatial dims
                pred_flat = pred_masks.view(num_queries, -1)
                gt_flat = gt_masks.view(num_gt, -1)

                # Compute pairwise intersection and union
                inter = torch.matmul(pred_flat, gt_flat.t())
                union = pred_flat.sum(-1, keepdim=True) + gt_flat.sum(-1).unsqueeze(0)
                dice = 1 - (2 * inter + self.eps) / (union + self.eps)

                return dice * self.weight


        class CrossEntropyLossCost:
            """Pairwise BCE cost between predicted and GT masks (for Hungarian matching)."""
            def __init__(self, weight=1.0):
                self.weight = weight

            def __call__(self, pred_instances, gt_instances, **kwargs):
                pred_masks = getattr(pred_instances, "masks", pred_instances)
                gt_masks = getattr(gt_instances, "masks", gt_instances)
                pred_masks = pred_masks.float()
                gt_masks = gt_masks.float()

                num_queries = pred_masks.shape[0]
                num_gt = gt_masks.shape[0]

                # Flatten spatial dims
                pred_flat = pred_masks.view(num_queries, -1)
                gt_flat = gt_masks.view(num_gt, -1)

                # Expand tensors for pairwise comparison
                pred_exp = pred_flat.unsqueeze(1).expand(-1, num_gt, -1)
                gt_exp = gt_flat.unsqueeze(0).expand(num_queries, -1, -1)

                # Pairwise BCE
                loss = F.binary_cross_entropy_with_logits(pred_exp, gt_exp, reduction='none')
                loss = loss.mean(dim=2)  # average over spatial pixels

                return loss * self.weight
import torch.nn as nn

class SimpleBinaryDiceLoss(nn.Module):
    def __init__(self, eps=1e-5, loss_weight=1.0):
        super().__init__()
        self.eps = eps
        self.loss_weight = loss_weight

    def forward(self, pred, target, **kwargs):
        # Accept shapes: [N, HW], [N, H, W], [N, 1, H, W], [N, C, H, W]
        # 1) ensure 4D
        pred = pred.float()
        target = target.float()

        if pred.dim() == 2:  # [N, HW]
            pred = pred.unsqueeze(1)  # [N, 1, HW]
            # reshape to square-ish if needed (fallback): keep as is and compute over last dim
            # we'll treat last dim as "pixels" and skip H,W indexing
            # -> handle this below
        if pred.dim() == 3:  # [N, H, W]
            pred = pred.unsqueeze(1)  # [N, 1, H, W]

        # If multi-class is accidentally passed, use last channel as "tumor"
        if pred.dim() == 4 and pred.size(1) > 1:
            pred = pred[:, -1:, ...]  # take the foreground channel

        # Make target 4D with a single channel as well
        if target.dim() == 2:  # [N, HW]
            target = target.unsqueeze(1)
        if target.dim() == 3:  # [N, H, W]
            target = target.unsqueeze(1)

        # If still 3D [N,1,HW], compute dice over that "HW" axis
        if pred.dim() == 3:  # [N,1,HW] rare fallback
            pred = torch.sigmoid(pred)
            inter = (pred * target).sum(dim=2)
            denom = pred.sum(dim=2) + target.sum(dim=2)
            dice = (2 * inter + self.eps) / (denom + self.eps)
            loss = 1 - dice.mean()
            return self.loss_weight * loss

        # Normal 4D path
        pred = torch.sigmoid(pred)
        inter = (pred * target).sum(dim=(2, 3))
        denom = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2 * inter + self.eps) / (denom + self.eps)
        loss = 1 - dice.mean()
        return self.loss_weight * loss

# register the custom loss
MMENGINE_MODELS.register_module(module=SimpleBinaryDiceLoss, name='SimpleBinaryDiceLoss', force=True)
print("✅ Registered SimpleBinaryDiceLoss")

# Register all required modules
MMENGINE_TASK_UTILS.register_module(module=HungarianAssigner, name='HungarianAssigner', force=True)
MMENGINE_TASK_UTILS.register_module(module=MaskPseudoSampler, name='MaskPseudoSampler', force=True)
MMENGINE_TASK_UTILS.register_module(module=ClassificationCost, name='ClassificationCost', force=True)
MMENGINE_TASK_UTILS.register_module(module=DiceCost, name='DiceCost', force=True)
MMENGINE_TASK_UTILS.register_module(module=CrossEntropyLossCost, name='CrossEntropyLossCost', force=True)

print("✅ Registered HungarianAssigner, MaskPseudoSampler, and cost functions into TASK_UTILS")
class SimpleBinaryDiceLoss(nn.Module):
    def __init__(self, eps=1e-5, loss_weight=1.0):
        super().__init__()
        self.eps = eps
        self.loss_weight = loss_weight
    def forward(self, pred, target, **kwargs):
        pred = torch.sigmoid(pred.float())
        target = target.float()
        if pred.dim() == 2:
            pred, target = pred.unsqueeze(1), target.unsqueeze(1)
        if pred.dim() == 3:
            pred, target = pred.unsqueeze(1), target.unsqueeze(1)
        if pred.dim() == 4 and pred.size(1) > 1:
            pred = pred[:, -1:, ...]
        inter = (pred * target).sum()
        denom = pred.sum() + target.sum()
        dice = (2 * inter + self.eps) / (denom + self.eps)
        return self.loss_weight * (1 - dice)

MMENGINE_MODELS.register_module(module=SimpleBinaryDiceLoss,
                                name='SimpleBinaryDiceLoss',
                                force=True)
print("✅ Registered SimpleBinaryDiceLoss")

# ---- Simple, shape-robust binary mask loss ----
class SimpleBinaryMaskLoss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, target, **kwargs):
        pred = pred.float()
        target = target.float()

        # Flatten both predictions and targets safely
        if pred.dim() > 1:
            pred = pred.view(pred.size(0), -1)
        if target.dim() > 1:
            target = target.view(target.size(0), -1)

        # Ensure batch sizes align
        if pred.shape != target.shape:
            min_len = min(pred.numel(), target.numel())
            pred = pred.reshape(-1)[:min_len]
            target = target.reshape(-1)[:min_len]

        loss = self.bce(pred, target)
        return self.loss_weight * loss

MMENGINE_MODELS.register_module(module=SimpleBinaryMaskLoss,
                                name='SimpleBinaryMaskLoss',
                                force=True)
print("✅ Registered SimpleBinaryMaskLoss")

from mmengine.registry import TRANSFORMS
import numpy as np

@TRANSFORMS.register_module(force=True)
class BinaryMaskFix:
    """Ensure segmentation masks contain only valid binary values (0 or 1)."""
    def __init__(self, threshold=0):
        self.threshold = threshold

    def __call__(self, results):
        mask = results.get("gt_seg_map", None)
        if mask is not None and isinstance(mask, np.ndarray):
            # Convert to grayscale-like binary map
            mask = (mask > self.threshold).astype(np.uint8)
            mask = np.clip(mask, 0, 1)
            results["gt_seg_map"] = mask
        return results



# ==========================================
# ✅ Register Custom Dataset (NEW ADDITION)
# ==========================================
from mmseg.datasets import BaseSegDataset
from mmengine.registry import DATASETS as MMENGINE_DATASETS
import cv2
import numpy as np
@MMENGINE_DATASETS.register_module(force=True)
class CustomDataset(BaseSegDataset):
    METAINFO = dict(
        classes=('background', 'tumor'),
        palette=[[0, 0, 0], [255, 0, 0]]
    )

    def __init__(self, max_samples=None, **kwargs):
        self.max_samples = max_samples
        super().__init__(img_suffix='.jpg', seg_map_suffix='.jpg', lazy_init=True, **kwargs)
        self.full_init()

    def load_data_list(self):
        data_list = super().load_data_list()
        if self.max_samples is not None:
            data_list = data_list[:self.max_samples]
        print(f"✅ Loaded {len(data_list)} image–mask pairs (limited dataset)")
        return data_list

    def get_seg_map_by_index(self, index):
        """Override to sanitize mask values on-the-fly."""
        seg_path = self.data_list[index]['seg_map_path']
        mask = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise FileNotFoundError(f"❌ Could not load mask: {seg_path}")

        # 🧤 Fix: Normalize mask values to 0 and 1
        unique_vals = np.unique(mask)
        if np.any(unique_vals > 1):
            mask = (mask > 0).astype(np.uint8)

        # Safety: clip to [0,1]
        mask = np.clip(mask, 0, 1)

        return mask

# ==========================================
# 🚀 Training Entry Point
# ==========================================
if __name__ == '__main__':

    cfg = get_brats_mask2former_config()
    print('>>> Using loss_dice:', cfg.model['decode_head']['loss_dice'])
# 🔁 Force-replace DiceLoss in the config
# Override both mask and dice losses
    cfg.model['decode_head']['loss_dice'] = dict(
        type='SimpleBinaryDiceLoss',
        loss_weight=5.0
    )

    cfg.model['decode_head']['loss_mask'] = dict(
        type='SimpleBinaryMaskLoss',
        loss_weight=5.0
    )

    print("🔁 Replaced loss_dice and loss_mask with safe custom versions")


    # Ensure our custom loss is used
    cfg.model['decode_head']['loss_cls'] = dict(
        type='CrossEntropyLoss',
        use_sigmoid=False,
        class_weight=[1.0, 1.0, 0.1],
        avg_non_ignore=True,
        loss_weight=1.0,
)

  # right after: cfg = get_brats_mask2former_config()
    dp = cfg.model['data_preprocessor']

# ✅ set exactly one of these:
    dp['size'] = (256, 256)       # choose a fixed size
    dp.pop('size_divisor', None)  # ensure it's not set

# optional: make your Resize explicit (ensures hard resize, no ratio keep)
    for key in ['train_dataloader', 'val_dataloader', 'test_dataloader']:
        if key in cfg:
            pipe = cfg[key]['dataset']['pipeline']
            # insert BinaryMaskFix before PackSegInputs
            for i, t in enumerate(pipe):
                if t.get('type') == 'PackSegInputs':
                    pipe.insert(i, dict(type='BinaryMaskFix'))
                    break


    init_default_scope('mmseg')

    print("✅ Using dataset:", cfg.data_root)
    print("🧠 Model:", cfg.model.type)
    # Build datasets
    train_dataset = DATASETS.build(cfg.train_dataloader['dataset'])
    val_dataset = DATASETS.build(cfg.val_dataloader['dataset'])

    # Build model
    model = build_segmentor(cfg.model)

    # Initialize runner
    runner = Runner.from_cfg(cfg)

    # Start training
    runner.train()
