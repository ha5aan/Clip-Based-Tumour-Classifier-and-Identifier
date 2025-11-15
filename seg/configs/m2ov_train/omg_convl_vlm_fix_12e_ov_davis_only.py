from mmdet.models.backbones import ConvNeXt
from mmengine.config import read_base
from seg.models.data_preprocessor import OVSAMVideoSegDataPreprocessor
from seg.models.detectors import Mask2formerVideo

with read_base():
    from .._base_.default_runtime import *
    from .._base_.schedules.schedule_12e import *

# model = dict(
#     type=Mask2formerVideo,
#     data_preprocessor=dict(type=OVSAMVideoSegDataPreprocessor),

#       backbone=dict(
#        type='ResNet',
#     depth=50,
#     num_stages=4,
#     out_indices=(0, 1, 2, 3),
#     frozen_stages=1,
#     norm_cfg=dict(type='BN', requires_grad=True),
#     norm_eval=True,
#     style='pytorch',
#     init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')
#     ),
# )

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

# dataset configuration
dataset_type = 'DAVIS'
data_root = 'data/DAVIS/'

train_dataloader = dict(
    batch_size=1,
    num_workers=2,
    dataset=dict(
        type=dataset_type,
        dataset_version='480p',
        ann_file='train_annotations.json',
        data_root=data_root,
        data_prefix=dict(
            img='JPEGImages/480p/',
            ann='Annotations/480p/'),
        test_mode=False,
    ),
    sampler=dict(type='DefaultSampler', shuffle=True),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    dataset=dict(
        type=dataset_type,
        dataset_version='480p',
        ann_file='val_annotations.json',
        data_root=data_root,
        data_prefix=dict(
            img='JPEGImages/480p/',
            ann='Annotations/480p/'),
        test_mode=True,
    ),
    sampler=dict(type='DefaultSampler', shuffle=False),
)
