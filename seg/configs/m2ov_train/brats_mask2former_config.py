# ==============================================
# File: brats_mask2former_config.py
# ==============================================

import os
from mmengine.config import Config

def get_brats_mask2former_config():
    print(os.getcwd())
    print("----------------------------------------------------------------")

    cfg_dict = dict(
        # ===================================
        # 🧠 MODEL
        # ===================================
        model=dict(
            type='Mask2FormerBraTS',
            data_preprocessor=dict(
                type='SegDataPreProcessor',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                bgr_to_rgb=True,
                pad_val=0,
                seg_pad_val=255,
                size_divisor=None,
            ),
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
            neck=None,

            # -----------------------------
            # Mask2Former Head (fixed schema)
            # -----------------------------
            decode_head=dict(
                type='Mask2FormerHead',
                in_channels=[256, 512, 1024, 2048],
                strides=[4, 8, 16, 32],
                feat_channels=256,
                out_channels=256,
                num_classes=2,    # background + tumor
                num_queries=100,  # mask queries
                num_transformer_feat_level=4,
                num_points=12544,              # number of sampled points per mask
                oversample_ratio=3.0,          # >1 to oversample, then importance sample
            importance_sample_ratio=0.75,  # fraction picked by importance sampling
             pixel_decoder=dict(
                    type='MSDeformAttnPixelDecoder',
                    in_channels=[256, 512, 1024, 2048],
                    strides=[4, 8, 16, 32],
                    feat_channels=256,
                    out_channels=256,
                    norm_cfg=dict(type='GN', num_groups=32),
                    act_cfg=dict(type='ReLU'),
                    num_outs=4,
                    encoder=dict(
                        num_layers=6,
                        layer_cfg=dict(
                            self_attn_cfg=dict(
                                # type='MultiScaleDeformableAttention',
                                embed_dims=256,
                                num_heads=8,
                                num_levels=4,    
                            
                                num_points=4,
                                im2col_step=64,       # used internally in deformable attention
                                dropout=0.0,
                                batch_first=True
                            ),
                            ffn_cfg=dict(
                                embed_dims=256,
                                feedforward_channels=1024,
                                ffn_drop=0.0,
                                act_cfg=dict(type='ReLU'),
                                add_identity=True
                            ),
                            norm_cfg=dict(type='LN'),
                            # operation_order=('self_attn', 'norm', 'ffn', 'norm')
                        )
                    )
                ),

                enforce_decoder_input_project=False,
                positional_encoding=dict(num_feats=128, normalize=True),

                # Transformer decoder with layer_cfg (new schema)
                transformer_decoder=dict(
                    # type='DetrTransformerDecoder',
                    return_intermediate=True,
                    num_layers=9,
                    layer_cfg=dict(
                        self_attn_cfg=dict(
                            # type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.0
                        ),
                        cross_attn_cfg=dict(
                            # type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.0
                        ),
                        ffn_cfg=dict(
                            embed_dims=256,
                            feedforward_channels=2048,
                            ffn_drop=0.0,
                            act_cfg=dict(type='ReLU'),
                            add_identity=True
                        ),
                        # operation_order=('cross_attn', 'norm', 'self_attn', 'norm', 'ffn', 'norm')
                    )
                ),

                # Losses
                loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0, class_weight=[1.0, 1.0,0.1], avg_non_ignore=True         # optional, quieter averaging
             ),
                loss_mask=dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=5.0),
                loss_dice=dict(type='DiceLoss',
                                use_sigmoid=True,    # enables binary behavior
                                naive_dice=True,     # skip class-wise indexing
                                loss_weight=5.0)
            ),

           # ✅ Minimal, registry-safe dummy assigner
            train_cfg=dict(
                assigner=dict(
                    type='HungarianAssigner',
                     match_costs=[
                    dict(type='ClassificationCost', weight=1.0),
                    dict(type='DiceCost', weight=5.0),
                    dict(type='CrossEntropyLossCost', weight=5.0)
                ]
                ),
            sampler=dict(type='MaskPseudoSampler')
            ),

            test_cfg=dict(mode='whole')
        ),

        # ===================================
        # 📁 DATASET
        # ===================================
        dataset_type='CustomDataset',
        data_root='H:/OMG-Seg/data/BraTS_MMSeg/',

        train_dataloader=dict(
            batch_size=2,
            num_workers=2,
            dataset=dict(
                type='CustomDataset',
                data_root='H:/OMG-Seg/data/BraTS_MMSeg/',
                data_prefix=dict(
                    img_path='images/train',
                    seg_map_path='annotations/train'),
                pipeline=[
                    dict(type='LoadImageFromFile'),
                    dict(type='LoadAnnotations'),
                    dict(type='Resize', scale=(256, 256)),
                    dict(type='RandomFlip', prob=0.5),
                    dict(type='PackSegInputs')
                ],
                metainfo=dict(
                    classes=('background', 'tumor'),
                    palette=[[0, 0, 0], [255, 0, 0]]
                ),
                # max_samples=200  # train on a small subset
            ),
            sampler=dict(type='DefaultSampler', shuffle=True)
        ),

        val_dataloader=dict(
            batch_size=1,
            num_workers=2,
            dataset=dict(
                type='CustomDataset',
                data_root='H:/OMG-Seg/data/BraTS_MMSeg/',
                data_prefix=dict(
                    img_path='images/val',
                    seg_map_path='annotations/val'),
                pipeline=[
                    dict(type='LoadImageFromFile'),
                    dict(type='LoadAnnotations'),
                    dict(type='Resize', scale=(256, 256)),
                    dict(type='PackSegInputs')
                ],
                metainfo=dict(
                    classes=('background', 'tumor'),
                    palette=[[0, 0, 0], [255, 0, 0]]
                ),
                # max_samples=50   # small val subset
            ),
            sampler=dict(type='DefaultSampler', shuffle=False)
        ),
        val_cfg=dict(type='ValLoop'),
        val_evaluator=dict(type='IoUMetric', iou_metrics=['mIoU']),

        # ✅ TEST LOOP (correctly separated with commas)
        test_dataloader=dict(
            batch_size=1,
            num_workers=2,
            dataset=dict(
                type='CustomDataset',
                data_root='H:/OMG-Seg/data/BraTS_MMSeg/',
                data_prefix=dict(
                    img_path='images/val',        # replace with 'images/test' if you have test data
                    seg_map_path='annotations/val'
                ),
                pipeline=[
                    dict(type='LoadImageFromFile'),
                    dict(type='LoadAnnotations'),
                    dict(type='Resize', scale=(256, 256)),
                    dict(type='PackSegInputs')
                ],
                metainfo=dict(
                    classes=('background', 'tumor'),
                    palette=[[0, 0, 0], [255, 0, 0]]
                ),
                # max_samples=50
            ),
            sampler=dict(type='DefaultSampler', shuffle=False)
        ),
        test_cfg=dict(type='TestLoop'),
        test_evaluator=dict(type='IoUMetric', iou_metrics=['mIoU']),

        # ===================================
        # ⚙️ OPTIMIZER & SCHEDULER
        # ===================================
        optim_wrapper=dict(optimizer=dict(type='AdamW', lr=1e-4, weight_decay=0.01)),
        param_scheduler=[dict(type='PolyLR', eta_min=1e-6, power=0.9, by_epoch=True)],

        # ===================================
        # 🧾 TRAINING SETTINGS
        # ===================================
        train_cfg=dict(by_epoch=True, max_epochs=5, val_interval=1),

        default_hooks=dict(
            checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=3, save_best='mIoU'),
            logger=dict(type='LoggerHook', interval=20)
        ),

        log_processor=dict(type='LogProcessor', window_size=10, by_epoch=True),

        log_level='INFO',
        work_dir='./work_dirs/brats_mask2former_small'
    )

    return Config(cfg_dict)