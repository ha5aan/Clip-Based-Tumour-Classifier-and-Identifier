# save as seg/configs/m2ov_train/try_build_head_only.py
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS as DET_MODELS

init_default_scope('mmdet')  # head lives in mmdet

decode_head_cfg = dict(
    type='Mask2FormerHead',
    in_channels=[256, 512, 1024, 2048],
    strides=[4, 8, 16, 32],
    feat_channels=256,
    out_channels=256,
    num_classes=2,
    num_queries=100,
    pixel_decoder=dict(
        type='MSDeformAttnPixelDecoder',
        in_channels=[256, 512, 1024, 2048],
        strides=[4, 8, 16, 32],
        feat_channels=256,
        out_channels=256,
        norm_cfg=dict(type='GN', num_groups=32),
        act_cfg=dict(type='ReLU'),
        encoder=dict(
            num_layers=6,
            layer_cfg=dict(
                self_attn_cfg=dict(
                    type='MultiScaleDeformableAttention',
                    embed_dims=256,
                    num_heads=8,
                    num_levels=4,
                    num_points=4,
                    im2col_step=64,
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
                operation_order=('self_attn','norm','ffn','norm')
            )
        )
    ),
    positional_encoding=dict(num_feats=128, normalize=True),
    transformer_decoder=dict(
        type='DetrTransformerDecoder',
        return_intermediate=True,
        num_layers=9,
        layer_cfg=dict(
            self_attn_cfg=dict(type='MultiheadAttention', embed_dims=256, num_heads=8, dropout=0.0),
            cross_attn_cfg=dict(type='MultiheadAttention', embed_dims=256, num_heads=8, dropout=0.0),
            ffn_cfg=dict(embed_dims=256, feedforward_channels=2048, ffn_drop=0.0, act_cfg=dict(type='ReLU')),
            operation_order=('cross_attn','norm','self_attn','norm','ffn','norm')
        )
    ),
    loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    loss_mask=dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=5.0),
    loss_dice=dict(type='DiceLoss', loss_weight=5.0)
)

print('Building head…')
head = DET_MODELS.build(decode_head_cfg)
print('OK!')
