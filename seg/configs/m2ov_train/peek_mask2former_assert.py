# save as seg/configs/m2ov_train/peek_mask2former_assert.py and run it
import inspect, os, sys
import mmdet.models.dense_heads.mask2former_head as m2f_head
import mmdet.models.layers.msdeformattn_pixel_decoder as px

print('--- Mask2FormerHead.__init__ source (first 200 lines) ---')
print(inspect.getsource(m2f_head.Mask2FormerHead.__init__)[:4000])

print('\n--- MSDeformAttnPixelDecoder signature ---')
print(inspect.signature(px.MSDeformAttnPixelDecoder.__init__))
