from typing import Dict, List
from torch import Tensor
from mmengine.registry import MODELS as MMENGINE_MODELS  
from mmseg.registry import MODELS as SEG_MODELS
from mmdet.registry import MODELS as DET_MODELS
from mmdet.models.detectors.single_stage import SingleStageDetector
from mmdet.structures import SampleList
from mmseg.registry import MODELS
from mmseg.structures import SegDataSample
from mmengine.structures import PixelData
import torch

@MMENGINE_MODELS.register_module(force=True)  # ✅ Add this new one
@SEG_MODELS.register_module(force=True)
@DET_MODELS.register_module(force=True)
@MODELS.register_module()
class Mask2FormerBraTS(SingleStageDetector):

    def __init__(
        self,
        backbone,
        neck=None,
        decode_head=None,
        train_cfg=None,
        test_cfg=None,
        data_preprocessor=None,
        init_cfg=None,
        pretrained=None,
    ):
        super(SingleStageDetector, self).__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg
        )

        # Build backbone/neck from MMSeg
        self.backbone = SEG_MODELS.build(backbone)
        self.neck = SEG_MODELS.build(neck) if neck is not None else None

        # 🔑 Build the Mask2Former head from **MMDet** so its pixel_decoder resolves
        decode_head_cfg = decode_head.copy()
        decode_head_cfg.update(train_cfg=train_cfg, test_cfg=test_cfg)
        self.decode_head = DET_MODELS.build(decode_head_cfg)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

    def extract_feat(self, inputs: Tensor):
        feats = self.backbone(inputs)
        if self.neck is not None:
            feats = self.neck(feats)
        return feats

    def loss(self, batch_inputs, batch_data_samples, train_cfg=None):
        feats = self.extract_feat(batch_inputs)
        return self.decode_head.loss(feats, batch_data_samples, train_cfg)

    def predict(self, batch_inputs, batch_data_samples, rescale=True):
        """Forward prediction function for Mask2FormerBraTS."""
        feats = self.extract_feat(batch_inputs)

        # ✅ Safely get test_cfg
        test_cfg = getattr(self, 'test_cfg', None)
        if test_cfg is None:
            test_cfg = {}

        # ✅ Handle metainfo shape differences
        # MMSeg expects list of dict metainfo, not SegDataSample objects
        if isinstance(batch_data_samples[0], SegDataSample):
            batch_img_metas = [s.metainfo for s in batch_data_samples]
        elif isinstance(batch_data_samples[0], dict):
            batch_img_metas = batch_data_samples
        else:
            raise TypeError(f"Unexpected type for batch_data_samples: {type(batch_data_samples[0])}")

        # ✅ Forward to head with correct type
        results = self.decode_head.predict(feats, batch_img_metas, test_cfg=test_cfg)

        # ✅ Add predictions back into data samples (this keeps consistency for val/test)
        return self.add_pred_to_datasample(batch_data_samples, results)

    def _forward(self, batch_inputs: Tensor, batch_data_samples: SampleList = None) -> List[Tensor]:
        feats = self.extract_feat(batch_inputs)
        return self.decode_head.forward(feats, batch_data_samples)

    def add_pred_to_datasample(self, batch_data_samples, preds):
        """Attach predictions to data samples with shape-safe conversion."""
        for data_sample, pred in zip(batch_data_samples, preds):

            # Case 1: Head returns dict
            if isinstance(pred, dict):
                if 'sem_seg' in pred:
                    seg_logits = pred['sem_seg']
                elif 'data' in pred:
                    seg_logits = pred['data']
                else:
                    seg_logits = pred
            else:
                seg_logits = pred

            # ✅ Convert [C,H,W] → [H,W] with argmax for multi-class or sigmoid for binary
            if isinstance(seg_logits, torch.Tensor):
                if seg_logits.ndim == 3 and seg_logits.shape[0] > 1:
                    # Multi-class (e.g., [2,256,256]) → take argmax
                    seg_pred = seg_logits.argmax(dim=0).unsqueeze(0)
                else:
                    # Binary (1 channel or logits) → threshold
                    seg_pred = (torch.sigmoid(seg_logits) > 0.5).long().unsqueeze(0)

                # Wrap into PixelData
                data_sample.pred_sem_seg = PixelData(data=seg_pred)

            else:
                raise TypeError(f"Unexpected prediction type: {type(seg_logits)}")

        return batch_data_samples

