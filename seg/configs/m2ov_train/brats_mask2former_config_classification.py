import os
from mmengine.config import Config

def get_brats_mask2former_cls_config():
    print(os.getcwd())
    print("----------------------------------------------------------------")

    cfg_dict = dict(

        custom_imports=dict(
            imports=[
                'seg.datasets.custom_dataset_cls',
                'seg.models.detectors.mask2former_bratis_classification'
            ],
            allow_failed_imports=False,
        ),

        # ===================================
        # 🧠 MODEL — CLIP ViT-B/32 + Mask2Former
        # ===================================
        model=dict(
            type='Mask2FormerBraTSCls',

            # -----------------------------
            # CLIP backbone settings
            # -----------------------------
            clip_model_name="ViT-B-32",
            clip_pretrained="openai",
            text_labels=[
                "a flair brain MRI scan",
                "a contrast-enhanced T1 MRI scan",
                "a T1 MRI scan",
                "a T2 MRI scan"
            ],
            feat_channels=256,     # must match pixel_decoder.in_channels
            patch_size=32,         # CLIP ViT-B/32

            # -----------------------------
            # Preprocessing
            # -----------------------------
            data_preprocessor=dict(
                type='SegDataPreProcessor',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                bgr_to_rgb=True,
                pad_val=0,
                seg_pad_val=255,
                size=(256, 256),
            ),

            # -----------------------------
            # Mask2Former Head (Segmentation)
            # -----------------------------
            decode_head=dict(
                type='Mask2FormerHead',

                # CLIP backbone provides 4 feature maps with 256 channels each
                in_channels=[256, 256, 256, 256],
                feat_channels=256,
                out_channels=256,
                strides=[4, 8, 16, 32],

                num_classes=2,
                ignore_index=255,

                num_queries=100,
                num_transformer_feat_level=4,

                # -----------------------------
                # Pixel Decoder
                # -----------------------------
                pixel_decoder=dict(
                    type='MSDeformAttnPixelDecoder',
                    in_channels=[256, 256, 256, 256],
                    strides=[4, 8, 16, 32],
                    feat_channels=256,
                    out_channels=256,
                    act_cfg=dict(type='ReLU'),
                    norm_cfg=dict(type='GN', num_groups=32),
                    num_outs=4,
                    encoder=dict(
                        num_layers=6,
                        layer_cfg=dict(
                            self_attn_cfg=dict(
                                embed_dims=256,
                                num_heads=8,
                                num_levels=4,
                                num_points=4,
                                im2col_step=64,
                                dropout=0.0,
                                batch_first=True,
                            ),
                            ffn_cfg=dict(
                                embed_dims=256,
                                feedforward_channels=1024,
                                ffn_drop=0.0,
                                act_cfg=dict(type='ReLU'),
                                add_identity=True,
                            ),
                            norm_cfg=dict(type='LN'),
                        ),
                    ),
                ),

                positional_encoding=dict(num_feats=128, normalize=True),

                transformer_decoder=dict(
                    return_intermediate=True,
                    num_layers=9,
                    layer_cfg=dict(
                        self_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
                        cross_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
                        ffn_cfg=dict(
                            embed_dims=256,
                            feedforward_channels=2048,
                            ffn_drop=0.0,
                            act_cfg=dict(type='ReLU'),
                            add_identity=True,
                        ),
                    ),
                ),

                # Losses
                loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    loss_weight=1.0,
                    class_weight=[1.0, 1.0],
                    avg_non_ignore=True,
                ),
                loss_mask=dict(type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=5.0),
                loss_dice=dict(type='SimpleBinaryDiceLoss', loss_weight=5.0),
            ),

            train_cfg=dict(
                assigner=dict(
                    type='HungarianAssigner',
                    match_costs=[
                        dict(type='ClassificationCost', weight=1.0),
                        dict(type='DiceCost', weight=5.0),
                        dict(type='CrossEntropyLossCost', weight=5.0),
                    ],
                ),
                sampler=dict(type='MaskPseudoSampler'),
            ),

            test_cfg=dict(mode='whole'),
        ),

        # ===================================
        # 📁 DATASET
        # ===================================
        dataset_type='CustomDatasetCls',
        data_root='H:/OMG-Seg/data/BraTS_MMSeg_SAMPLED/',

        train_dataloader=dict(
            batch_size=4,
            num_workers=10,
            persistent_workers=True,
            prefetch_factor=2,
            pin_memory=True,
            dataset=dict(
                type='CustomDatasetCls',
                data_root='H:/OMG-Seg/data/BraTS_MMSeg_SAMPLED/',
                data_prefix=dict(
                    img_path='images/train',
                    seg_map_path='annotations/train',
                ),
                labels_csv='H:/OMG-Seg/data/BraTS_MMSeg_SAMPLED/labels.csv',
                pipeline=[
                    dict(type='LoadImageFromFile'),
                    dict(type='LoadAnnotations', reduce_zero_label=False),
                    dict(type='Resize', scale=(256, 256)),
                    dict(type='RandomFlip', prob=0.5),
                    dict(type='PackSegInputs'),
                ],
                metainfo=dict(
                    classes=('background', 'tumor'),
                    palette=[[0, 0, 0], [255, 0, 0]],
                ),
                    # max_samples=10000,
            ),
            sampler=dict(type='DefaultSampler', shuffle=True),
        ),

        val_dataloader=dict(
            batch_size=1,
            num_workers=4,
            dataset=dict(
                type='CustomDatasetCls',
                data_root='H:/OMG-Seg/data/BraTS_MMSeg_SAMPLED/',
                data_prefix=dict(
                    img_path='images/val',
                    seg_map_path='annotations/val',
                ),
                labels_csv='H:/OMG-Seg/data/BraTS_MMSeg_SAMPLED/labels.csv',
                pipeline=[
                    dict(type='LoadImageFromFile'),
                    dict(type='LoadAnnotations', reduce_zero_label=False),
                    dict(type='Resize', scale=(256, 256)),
                    dict(type='PackSegInputs'),
                ],
                metainfo=dict(
                    classes=('background', 'tumor'),
                    palette=[[0, 0, 0], [255, 0, 0]],
                ),
                    # max_samples=2500,
            ),
            sampler=dict(type='DefaultSampler', shuffle=False),
        ),

        val_cfg=dict(type='ValLoop'),
        val_evaluator=dict(type='IoUMetric', iou_metrics=['mIoU'], output_dir='./work_dirs/val_results'),

        test_cfg=dict(type='TestLoop'),
        test_evaluator=dict(type='IoUMetric', iou_metrics=['mIoU'], output_dir='./work_dirs/test_results'),

        # ===================================
        # ⚙️ OPTIMIZER & SCHEDULER
        # ===================================
        optim_wrapper=dict(
            optimizer=dict(type='AdamW', lr=1e-4, weight_decay=0.01),
        ),
        param_scheduler=[ dict(type='PolyLR', eta_min=1e-6, power=0.9, by_epoch=True) ],

        # ===================================
        # 🧾 TRAINING SETTINGS
        # ===================================
        train_cfg=dict(by_epoch=True, max_epochs=20, val_interval=1),

        default_hooks=dict(
            checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=3, save_best='mIoU'),
            logger=dict(type='LoggerHook', interval=20),
        ),

        log_processor=dict(type='LogProcessor', window_size=10, by_epoch=True),
        log_level='INFO',
        work_dir='./work_dirs/brats_mask2former_clip',
    )

    return Config(cfg_dict)
