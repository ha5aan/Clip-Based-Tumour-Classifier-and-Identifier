import os
import sys
import importlib
import torch.nn as nn
import numpy as np
import cv2
from datetime import datetime
# ✅ Add OMG-Seg root dynamically
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../'))
sys.path.insert(0, repo_root)

# ==========================================
# ✅ Registry Imports (MUST COME FIRST)
# ==========================================
from mmengine.registry import (
    TRANSFORMS as MMENGINE_TRANSFORMS,
    MODELS as MMENGINE_MODELS,
    METRICS as MMENGINE_METRICS,
    DATASETS as MMENGINE_DATASETS,
    TASK_UTILS as MMENGINE_TASK_UTILS,
)
from mmseg.registry import MODELS as SEG_MODELS
from mmdet.registry import MODELS as DET_MODELS
from mmengine.registry import init_default_scope
from mmseg.registry import DATASETS
from mmseg.models import build_segmentor
from mmengine.runner import Runner

# ✅ Register Mask2FormerHead (after MODELS import)
from mmseg.models.decode_heads import Mask2FormerHead
MMENGINE_MODELS.register_module(module=Mask2FormerHead, name='Mask2FormerHead', force=True)
print("✅ Registered Mask2FormerHead")

# ==========================================
# ✅ Register MMSeg DiceLoss explicitly (to fix missing registry)
# ==========================================
try:
    from mmseg.models.losses import DiceLoss
    MMENGINE_MODELS.register_module(module=DiceLoss, name='DiceLoss', force=True)
    SEG_MODELS.register_module(module=DiceLoss, name='DiceLoss', force=True)
    print("✅ Registered original MMSeg DiceLoss")
except Exception as e:
    print(f"⚠️ Could not register DiceLoss automatically: {e}")


from mmengine import MODELS as MMENGINE_MODELS
from mmseg.registry import MODELS as SEG_MODELS
from mmdet.registry import MODELS as DET_MODELS

class SimpleBinaryDiceLoss(nn.Module):
    def __init__(self, eps=1e-5, loss_weight=1.0):
        super().__init__()
        self.eps = eps
        self.loss_weight = loss_weight

    def forward(self, pred, target, **kwargs):
        pred = pred.float()
        target = target.float()

        if pred.dim() == 2:
            pred = pred.unsqueeze(1)
        if pred.dim() == 3:
            pred = pred.unsqueeze(1)
        if pred.dim() == 4 and pred.size(1) > 1:
            pred = pred[:, -1:, ...]

        if target.dim() == 2:
            target = target.unsqueeze(1)
        if target.dim() == 3:
            target = target.unsqueeze(1)

        pred = torch.sigmoid(pred)
        inter = (pred * target).sum(dim=(2, 3))
        denom = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2 * inter + self.eps) / (denom + self.eps)
        loss = 1 - dice.mean()
        return self.loss_weight * loss

# ✅ register globally
for reg in [MMENGINE_MODELS, SEG_MODELS, DET_MODELS]:
    reg.register_module(module=SimpleBinaryDiceLoss, name='SimpleBinaryDiceLoss', force=True)
print("✅ Registered SimpleBinaryDiceLoss in all registries")
# ==========================================
# ✅ Robust Transform Import
# ==========================================
def safe_import_transform(module_paths, class_names):
    for module_path in module_paths:
        try:
            mod = importlib.import_module(module_path)
            found = {cls: getattr(mod, cls) for cls in class_names if hasattr(mod, cls)}
            if found:
                return found
        except ImportError:
            continue
    raise ImportError(f"❌ None of these paths contained {class_names}: {module_paths}")

transform_sources = [
    "mmseg.datasets.transforms",
    "mmseg.datasets.transforms.loading",
    "mmseg.datasets.pipelines",
]
needed_classes = ["LoadImageFromFile", "LoadAnnotations", "Resize", "RandomFlip", "PackSegInputs"]
found_transforms = safe_import_transform(transform_sources, needed_classes)
for name, cls in found_transforms.items():
    MMENGINE_TRANSFORMS.register_module(module=cls, name=name, force=True)
print("✅ Registered dataset transforms:", list(found_transforms.keys()))

# ==========================================
# ✅ Metric Registration
# ==========================================
try:
    from mmseg.evaluation.metrics.iou_metric import IoUMetric
except ImportError:
    from mmseg.evaluation import IoUMetric
MMENGINE_METRICS.register_module(module=IoUMetric, name='IoUMetric', force=True)
print("✅ Registered metric: IoUMetric")

# ==========================================
# ✅ Register deformable decoder + transformer layers
# ==========================================
from mmdet.models.layers.msdeformattn_pixel_decoder import (
    MSDeformAttnPixelDecoder, MultiScaleDeformableAttention
)
from mmdet.models.layers.transformer.mask2former_layers import (
    DetrTransformerDecoder, DetrTransformerDecoderLayer
)

SEG_MODELS.register_module(module=MSDeformAttnPixelDecoder, name='MSDeformAttnPixelDecoder', force=True)
SEG_MODELS.register_module(module=DetrTransformerDecoder, name='DetrTransformerDecoder', force=True)
SEG_MODELS.register_module(module=DetrTransformerDecoderLayer, name='DetrTransformerDecoderLayer', force=True)
SEG_MODELS.register_module(module=MultiScaleDeformableAttention, name='MultiScaleDeformableAttention', force=True)

MMENGINE_MODELS.register_module(module=MSDeformAttnPixelDecoder, name='MSDeformAttnPixelDecoder', force=True)
MMENGINE_MODELS.register_module(module=DetrTransformerDecoder, name='DetrTransformerDecoder', force=True)
MMENGINE_MODELS.register_module(module=DetrTransformerDecoderLayer, name='DetrTransformerDecoderLayer', force=True)
print("✅ Registered deformable pixel decoder and transformer layers")

# ==========================================
# ✅ Import Model + Config
# ==========================================
from seg.models.detectors.mask2former_bratis_classification import Mask2FormerBraTSCls
from seg.configs.m2ov_train.brats_mask2former_config_classification import (
    get_brats_mask2former_cls_config,
)
from mmseg.models import SegDataPreProcessor
from mmseg.models.backbones import ResNet

MMENGINE_MODELS.register_module(module=Mask2FormerBraTSCls, name='Mask2FormerBraTSCls', force=True)
MMENGINE_MODELS.register_module(module=SegDataPreProcessor, name='SegDataPreProcessor', force=True)
MMENGINE_MODELS.register_module(module=ResNet, name='ResNet', force=True)

print("✅ Registered Mask2FormerBraTSCls, SegDataPreProcessor, and ResNet")

# ============================================================
# 🧩 Register assigners, samplers, and loss/cost modules
# ============================================================
from mmdet.models.task_modules.assigners import HungarianAssigner
from mmdet.models.task_modules.samplers import MaskPseudoSampler
from mmseg.models.losses import CrossEntropyLoss

MMENGINE_MODELS.register_module(module=CrossEntropyLoss, name='CrossEntropyLoss', force=True)

# --- Define Fallback Cost Classes (for MMDet compatibility) ---
import torch
import torch.nn.functional as F

class ClassificationCost:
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
        gt_labels = gt_labels.long().clamp(0, num_classes - 1)
        pred_probs = pred_logits.softmax(-1)
        cost = -pred_probs[:, gt_labels]
        return torch.nan_to_num(cost, nan=0.0, posinf=1e3, neginf=1e3) * self.weight

class DiceCost:
    """Pairwise Dice cost between predicted and GT masks."""
    def __init__(self, weight=1.0, eps=1e-5):
        self.weight = weight
        self.eps = eps

    def __call__(self, pred_instances, gt_instances, **kwargs):
        pred_masks = getattr(pred_instances, "masks", pred_instances).float().sigmoid()
        gt_masks = getattr(gt_instances, "masks", gt_instances).float()

        num_queries = pred_masks.shape[0]  # e.g. 100
        num_gt = gt_masks.shape[0]         # e.g. 2

        # Flatten spatial dims
        pred_flat = pred_masks.view(num_queries, -1)
        gt_flat = gt_masks.view(num_gt, -1)

        # Compute pairwise intersections [num_queries, num_gt]
        inter = torch.matmul(pred_flat, gt_flat.t())

        # Compute sums
        pred_sum = pred_flat.sum(-1, keepdim=True)
        gt_sum = gt_flat.sum(-1).unsqueeze(0)

        # Compute pairwise Dice distance (1 - Dice coefficient)
        dice = 1 - (2 * inter + self.eps) / (pred_sum + gt_sum + self.eps)

        return dice * self.weight


class CrossEntropyLossCost:
    """Pairwise BCE loss cost for Hungarian matching."""
    def __init__(self, weight=1.0):
        self.weight = weight

    def __call__(self, pred_instances, gt_instances, **kwargs):
        pred_masks = getattr(pred_instances, "masks", pred_instances).float()
        gt_masks = getattr(gt_instances, "masks", gt_instances).float()

        num_queries = pred_masks.shape[0]  # e.g., 100
        num_gt = gt_masks.shape[0]         # e.g., 2

        # Flatten spatial dimensions
        pred_flat = pred_masks.view(num_queries, -1)
        gt_flat = gt_masks.view(num_gt, -1)

        # Expand to [num_queries, num_gt, H*W]
        pred_exp = pred_flat.unsqueeze(1).expand(-1, num_gt, -1)
        gt_exp = gt_flat.unsqueeze(0).expand(num_queries, -1, -1)

        # Compute BCE loss pairwise
        loss = F.binary_cross_entropy_with_logits(pred_exp, gt_exp, reduction='none')
        loss = loss.mean(dim=2)  # average over pixels → [num_queries, num_gt]

        return loss * self.weight


from mmengine.registry import TASK_UTILS as MMENGINE_TASK_UTILS
MMENGINE_TASK_UTILS.register_module(module=HungarianAssigner, name='HungarianAssigner', force=True)
MMENGINE_TASK_UTILS.register_module(module=MaskPseudoSampler, name='MaskPseudoSampler', force=True)
MMENGINE_TASK_UTILS.register_module(module=ClassificationCost, name='ClassificationCost', force=True)
MMENGINE_TASK_UTILS.register_module(module=DiceCost, name='DiceCost', force=True)
MMENGINE_TASK_UTILS.register_module(module=CrossEntropyLossCost, name='CrossEntropyLossCost', force=True)
print("✅ Registered HungarianAssigner, MaskPseudoSampler, and cost functions")

# ============================================================
# ✅ Define Custom Losses
# ============================================================
class SimpleBinaryDiceLoss(nn.Module):
    def __init__(self, eps=1e-5, loss_weight=1.0):
        super().__init__()
        self.eps = eps
        self.loss_weight = loss_weight
    def forward(self, pred, target, **kwargs):
        pred = torch.sigmoid(pred.float())
        target = target.float()
        inter = (pred * target).sum()
        denom = pred.sum() + target.sum()
        dice = (2 * inter + self.eps) / (denom + self.eps)
        return self.loss_weight * (1 - dice)

class SimpleBinaryMaskLoss(nn.Module):
    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.bce = nn.BCEWithLogitsLoss()
    def forward(self, pred, target, **kwargs):
        pred = pred.float().view(pred.size(0), -1)
        target = target.float().view(target.size(0), -1)
        return self.loss_weight * self.bce(pred, target)

MMENGINE_MODELS.register_module(module=SimpleBinaryDiceLoss, name='SimpleBinaryDiceLoss', force=True)
MMENGINE_MODELS.register_module(module=SimpleBinaryMaskLoss, name='SimpleBinaryMaskLoss', force=True)
print("✅ Registered SimpleBinaryDiceLoss and SimpleBinaryMaskLoss")

from mmengine.hooks import Hook
import os

class EpochScoreLogger(Hook):
    """Custom hook to log validation metrics per epoch — includes per-class IoU."""
    priority = 'LOW'

    def __init__(self, log_dir='./work_dirs/logs', filename='epoch_metrics.txt'):
        self.log_dir = log_dir
        self.filename = filename
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, filename)

        # clear/create file with header
        with open(self.log_path, 'w') as f:
            f.write("epoch, lr, train_loss, mIoU, mAcc, aAcc, bg_IoU, tumor_IoU\n")

    def after_val_epoch(self, runner, metrics=None):
        if metrics is None:
            metrics = runner.message_hub.get_info('val/metrics') or {}

        epoch = runner.epoch + 1
        lr = runner.optim_wrapper.optimizer.param_groups[0]['lr']
        train_loss = runner.message_hub.get_scalar('train/loss').mean() if runner.message_hub.get_scalar('train/loss') else 0.0

        # Extract global metrics
        mIoU = float(metrics.get('mIoU', 0.0))
        mAcc = float(metrics.get('mAcc', 0.0))
        aAcc = float(metrics.get('aAcc', 0.0))

        # 🧠 Robust extraction: handle both dict and flat key formats
        bg_IoU, tumor_IoU = 0.0, 0.0

        if 'IoU' in metrics and isinstance(metrics['IoU'], dict):
            bg_IoU = float(metrics['IoU'].get('background', 0.0))
            tumor_IoU = float(metrics['IoU'].get('tumor', 0.0))
        else:
            bg_IoU = float(metrics.get('IoU.background', 0.0))
            tumor_IoU = float(metrics.get('IoU.tumor', 0.0))

        # Write to file
        with open(self.log_path, 'a') as f:
            f.write(f"{epoch}, {lr:.6f}, {train_loss:.4f}, {mIoU:.4f}, {mAcc:.4f}, {aAcc:.4f}, {bg_IoU:.4f}, {tumor_IoU:.4f}\n")

        print(f"📊 [Epoch {epoch}] mIoU={mIoU:.2f}, bgIoU={bg_IoU:.2f}, tumorIoU={tumor_IoU:.2f}")
        print(f"🔍 [Debug keys] {list(metrics.keys())}")




# ============================================================
# ✅ BinaryMaskFix Transform
# ============================================================
from mmseg.registry import TRANSFORMS
from mmengine.registry import TRANSFORMS as MMENGINE_TRANSFORMS

@TRANSFORMS.register_module()
@MMENGINE_TRANSFORMS.register_module()
class BinaryMaskFix:
    """Convert grayscale JPG masks into binary labels (0 or 1)."""
    def __init__(self, threshold=128):
        self.threshold = threshold

    def __call__(self, results):
        if 'gt_seg_map' in results:
            mask = results['gt_seg_map']
            if isinstance(mask, np.ndarray):
                mask = (mask >= self.threshold).astype('int64')
            else:
                import torch
                if isinstance(mask, torch.Tensor):
                    mask = (mask >= self.threshold).long().cpu().numpy()
                else:
                    # fallback: try numpy conversion
                    mask = (np.array(mask) >= self.threshold).astype('int64')
            results['gt_seg_map'] = mask            
            # ensure uint8 type
            # mask = mask.astype('uint8')

            # main fix: correct threshold for JPG masks
            # mask = (mask >= self.threshold).astype('uint8')

            # safety clamp
            # mask = np.clip(mask, 0, 1)

            results['gt_seg_map'] = mask

        return results


print("✅ Registered BinaryMaskFix in both mmseg and mmengine registries")


# ============================================================
# ✅ Custom Dataset
# ============================================================
# from mmseg.datasets import BaseSegDataset

# @MMENGINE_DATASETS.register_module(force=True)
# class CustomDataset(BaseSegDataset):
#     METAINFO = dict(classes=("background", "tumor"), palette=[[0, 0, 0], [255, 0, 0]])
#     def __init__(self, max_samples=None, **kwargs):
#         self.max_samples = max_samples
#         # 🔄 Change seg_map_suffix to '.png' if your masks are PNGs
#         super().__init__(img_suffix=".jpg", seg_map_suffix=".jpg", lazy_init=True, **kwargs)
#         # super().__init__(img_suffix=".png", seg_map_suffix=".png", lazy_init=True, **kwargs)
#         self.full_init()

#     def load_data_list(self):
#         data_list = super().load_data_list()
#         if self.max_samples is not None:
#             data_list = data_list[:self.max_samples]
#         print(f"✅ Loaded {len(data_list)} image–mask pairs (limited dataset)")
#         return data_list

#     def get_seg_map_by_index(self, index):
#         seg_path = self.data_list[index]["seg_map_path"]
#         mask = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
#         if mask is None:
#             raise FileNotFoundError(f"❌ Could not load mask: {seg_path}")
#         return np.clip((mask > 0).astype(np.uint8), 0, 1)
# ============================================================
# ✅ Register Custom Dataset (Segmentation + Classification)
# ============================================================
import os
import cv2
import numpy as np
import pandas as pd
from mmseg.datasets import BaseSegDataset
from mmengine.registry import DATASETS as MMENGINE_DATASETS
from mmseg.registry import DATASETS as MMSEG_DATASETS

@MMENGINE_DATASETS.register_module(force=True)
@MMSEG_DATASETS.register_module(force=True)
class CustomDatasetCls(BaseSegDataset):
    METAINFO = dict(
        classes=('background', 'tumor'),
        palette=[[0, 0, 0], [255, 0, 0]]
    )

    def __init__(self, max_samples=None, labels_csv=None, **kwargs):
        """
        Args:
            max_samples (int): Optional, limit dataset size for debugging.
            labels_csv (str): Optional CSV file with columns [filename, label].
        """
        self.max_samples = max_samples
        self.labels_csv = labels_csv
        self.labels_dict = {}

        if 'labels_csv' in kwargs:
            kwargs.pop('labels_csv')

        # ✅ Load classification labels if CSV exists
        if labels_csv and os.path.exists(labels_csv):
            df = pd.read_csv(labels_csv)
            self.labels_dict = dict(zip(df['filename'], df['label']))
            print(f"✅ Loaded {len(self.labels_dict)} classification labels from CSV.")
        elif labels_csv:
            print(f"⚠️ Warning: labels_csv not found: {labels_csv}")

        super().__init__(img_suffix='.jpg', seg_map_suffix='.png', lazy_init=True, **kwargs)
        self.full_init()

    def load_data_list(self):
        """Load image–mask pairs and optionally limit sample count."""
        data_list = super().load_data_list()
        if self.max_samples is not None:
            data_list = data_list[:self.max_samples]
        print(f"✅ Loaded {len(data_list)} image–mask pairs (limited dataset)")
        return data_list

    def get_seg_map_by_index(self, index):
        """Ensure binary masks (0=background, 1=tumor)."""
        seg_path = self.data_list[index]["seg_map_path"]
        mask = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"❌ Missing mask file: {seg_path}")
        mask = np.where(mask > 0, 1, 0).astype(np.uint8)
        if index < 3:
            print(f"🧩 Mask[{index}] unique values:", np.unique(mask))
        return mask

    def get_data_info(self, index):
        """Attach classification label (from CSV or filename prefix)."""
        data_info = super().get_data_info(index)
        img_filename = os.path.basename(data_info['img_path'])

        cls_label = self.labels_dict.get(img_filename)
        if cls_label is None:
            # auto-detect modality prefix
            for mod, label in {'flair': 0, 't1ce': 1, 't1': 2, 't2': 3}.items():
                if img_filename.lower().startswith(mod):
                    cls_label = label
                    break
            if cls_label is None:
                cls_label = 0

        data_info['cls_label']  = int(cls_label)
        return data_info

# ============================================================
# 🚀 TRAINING ENTRY POINT
# ============================================================
if __name__ == "__main__":
    import os
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")  # ✅ for precise CUDA debugging

    print(os.getcwd())
    print("----------------------------------------------------------------")

    cfg = get_brats_mask2former_cls_config()
    cfg.model['decode_head']['loss_dice'] = dict(
    type='SimpleBinaryDiceLoss',
    loss_weight=5.0
)

    # cfg.model.pop('classification_head', None)

    # ✅ Make sure decode_head ignores 255 labels
    # ✅ Force required loss parameters for Mask2Former head
    decode_head = cfg.model["decode_head"]
    decode_head["ignore_index"] = 255
# ✅ Fix default class weights for Mask2Former
    if decode_head["loss_cls"].get("class_weight", None) is not None:
        num_classes = decode_head["num_classes"]
        cw = list(decode_head["loss_cls"]["class_weight"])
        needed = num_classes + 1  # include no-object
        if len(cw) < needed:
            cw = cw + [cw[-1]] * (needed - len(cw))
        decode_head["loss_cls"]["class_weight"] = cw

    print("🧩 Final decode_head.loss_cls.class_weight:", decode_head["loss_cls"]["class_weight"])

    dp = cfg.model["data_preprocessor"]
    dp["size"] = (256, 256)
    dp.pop("size_divisor", None)

    # ✅ Insert BinaryMaskFix across all dataloaders
    for key in ['train_dataloader', 'val_dataloader', 'test_dataloader']:
        dataloader_cfg = cfg.get(key, None)
        if dataloader_cfg and 'dataset' in dataloader_cfg:
            pipe = dataloader_cfg['dataset']['pipeline']
            for i, t in enumerate(pipe):
                if t.get('type') == 'PackSegInputs':
                    pipe.insert(i, dict(type='BinaryMaskFix'))
                    print(f"✅ Inserted BinaryMaskFix in {key} pipeline")
                    break

    # ✅ Disable test stage for training-only run
    cfg.test_dataloader = None
    cfg.test_cfg = None
    cfg.test_evaluator = None
    print(cfg.train_dataloader["dataset"])
    train_dataset = DATASETS.build(cfg.train_dataloader["dataset"])
    val_dataset = DATASETS.build(cfg.val_dataloader["dataset"])
    # --- Sanity check ---
    def sanity_check_masks(ds):
        print("🔍 Checking masks for tumor presence (safe version)...")
        tumor_count = 0
        for i in range(min(50, len(ds))):
            try:
                item = ds[i]  # get full item (includes data_samples)
                if "data_samples" not in item:
                    continue
                mask = item["data_samples"].gt_sem_seg.data.squeeze().cpu().numpy()
                if np.any(mask > 0):
                    tumor_count += 1
            except Exception as e:
                print(f"⚠️ Skipped {i}: {e}")
        print(f"✅ {tumor_count}/50 masks contain tumor regions")
        assert tumor_count > 0, "❌ No tumor pixels found! Check BinaryMaskFix or dataset loading."


    sanity_check_masks(train_dataset)
    print(f"✅ Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    # ✅ Quick sanity mask check
    from pathlib import Path
    def quick_mask_check(ds, n=10):
        bad = 0
        for i in range(min(n, len(ds))):
            item = ds[i]
            mask = item['data_samples'].gt_sem_seg.data.squeeze().cpu().numpy()
            uniq = set(int(x) for x in np.unique(mask))
            if not uniq.issubset({0, 1}):
                print(f"⚠️ Non-binary labels {uniq} at index {i}")
                bad += 1
        if bad == 0:
            print(f"✅ Sanity check: first {n} masks strictly {{0,1}}")

    quick_mask_check(train_dataset)
    quick_mask_check(val_dataset)

    # ✅ Debug one sample
    print("🔎 Sample keys:", train_dataset[0].keys())
    ds = train_dataset[0]['data_samples']
    print("🧪 mask shape:", ds.gt_sem_seg.data.shape,
          " unique:", np.unique(ds.gt_sem_seg.data.cpu().numpy()))

# 🔍 Check dataset labels again just before model init
    def verify_labels(ds):
        unique_vals = set()
        for i in range(min(50, len(getattr(ds, "data_list", [])))):
            try:
                m = ds.get_seg_map_by_index(i)
                unique_vals.update(np.unique(m))
            except Exception as e:
                print(f"⚠️ Skipped index {i} due to error: {e}")
            unique_vals.update(np.unique(m))
        print(f"🧩 Dataset unique labels found: {unique_vals}")
        if not unique_vals.issubset({0, 1}):
            raise ValueError(f"❌ Invalid label values detected: {unique_vals}. Expected only 0 or 1.")

    verify_labels(train_dataset)
    verify_labels(val_dataset)

    model = build_segmentor(cfg.model)
    runner = Runner.from_cfg(cfg)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    unique_dir = f"./work_dirs/brats_mask2former_clip_{timestamp}"

    cfg.work_dir = unique_dir
    runner.register_hook(EpochScoreLogger(log_dir='./work_dirs/logs'))

    print("🚀 Starting training for joint segmentation + classification...")
    runner.train()
