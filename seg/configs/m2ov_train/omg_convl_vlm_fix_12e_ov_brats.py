from mmdet.models.backbones import ConvNeXt
from mmengine.config import read_base
from seg.models.data_preprocessor import OVSAMVideoSegDataPreprocessor
from seg.models.detectors import Mask2formerVideo

with read_base():
    from .._base_.default_runtime import *
    from .._base_.schedules.schedule_12e import *

# =========================================
# 🧠 MODEL CONFIGURATION
# =========================================
model = dict(
    type=Mask2formerVideo,
    data_preprocessor=dict(type=OVSAMVideoSegDataPreprocessor),
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50'),
    ),
)

# =========================================
# 📁 DATASET CONFIGURATION
# =========================================
# Folder structure:
# data/BraTSData/
# ├── flair/training/{normal, seg, tumor}
# ├── t1/training/{normal, seg, tumor}
# ├── t1ce/training/{normal, seg, tumor}
# ├── t2/training/{normal, seg, tumor}

dataset_type = 'BraTSDataset'   # Custom dataset class you'll define
data_root = 'data/BraTSData/'

train_dataloader = dict(
    batch_size=2,
    num_workers=0,  # safer for Windows
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        split='train',
        modalities=['flair', 't1', 't1ce', 't2'],
        augmentations=True,
    ),
    sampler=dict(type='DefaultSampler', shuffle=True),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        split='val',
        modalities=['flair', 't1', 't1ce', 't2'],
        augmentations=False,
    ),
    sampler=dict(type='DefaultSampler', shuffle=False),
)

# =========================================
# ⚙️ TRAINING SETTINGS
# =========================================
train_cfg = dict(
    by_epoch=True,
    max_epochs=50,
    val_interval=1
)

# =========================================
# 🧾 LOGGING & CHECKPOINTS
# =========================================
log_level = 'INFO'

log_processor = dict(
    type='LogProcessor',
    window_size=10,
    by_epoch=True
)

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=20),  # print progress every 20 steps
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=5),  # save every epoch
    sampler_seed=dict(type='DistSamplerSeedHook')
)

# =========================================
# 💾 OUTPUT DIRECTORY
# =========================================
work_dir = './work_dirs/brats_train'
