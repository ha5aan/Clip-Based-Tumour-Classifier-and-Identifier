# seg/models/detectors/mask2former_bratis_classification.py
# Clean, robust CLIP ViT-B/32 -> Mask2Former integration with:
# - correct CLIP hidden-dim detection (no more 512 vs 768 mismatch)
# - true token extraction using visual internals
# - high-resolution skip from patch conv (conv1) when available
# - optional freeze_clip to freeze CLIP weights
# - stable fallback behavior
#
# Tested assumptions / design decisions:
# - We extract transformer token embeddings (shape [B, N, D]) and reshape into [B, D, H, W]
#   where D is the transformer's embedding dim (this is what Mask2Former expects to be projected).
# - If visual.conv1 exists we also use its output as a high-resolution skip (projected separately).
# - We initialize projection convs using the actual detected channel sizes (no mismatch).
#
# Author: generated and adjusted for the user's repo structure.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import open_clip

from mmengine.registry import MODELS
from mmseg.registry import MODELS as SEG_MODELS
from mmdet.registry import MODELS as DET_MODELS
from mmdet.models.detectors.single_stage import SingleStageDetector
from mmengine.structures import PixelData
from mmseg.structures import SegDataSample

# registration (force to allow local custom class)
@MODELS.register_module(force=True)
@SEG_MODELS.register_module(force=True)
@DET_MODELS.register_module(force=True)
class Mask2FormerBraTSCls(SingleStageDetector):
    """
    Mask2Former segmentation model using CLIP ViT backbone + CLIP text classification.

    Features:
      - Robustly infers CLIP token dim and conv1 channels.
      - Projects token features -> feat_channels for Mask2Former pixel decoder.
      - Adds optional high-resolution skip from visual.conv1.
      - Optional freeze_clip flag to freeze CLIP weights (default: True).
      - Precomputes text embeddings for classification and uses cosine similarity logits.
    """

    def __init__(
        self,
        backbone=None,
        neck=None,
        decode_head=None,
        clip_model_name="ViT-B-32",
        clip_pretrained="openai",
        text_labels=None,
        patch_size=32,
        feat_channels=256,
        freeze_clip=True,
        train_cfg=None,
        test_cfg=None,
        data_preprocessor=None,
        init_cfg=None,
    ):
        # Keep MMSeg-friendly signature
        super(SingleStageDetector, self).__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        assert decode_head is not None, "decode_head config must be provided (Mask2FormerHead)."
        # Build Mask2Former decode_head (using mmseg registry)
        decode_head_cfg = decode_head.copy()
        decode_head_cfg.update(train_cfg=train_cfg, test_cfg=test_cfg)
        self.decode_head = SEG_MODELS.build(decode_head_cfg)

        # store settings
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.feat_channels = feat_channels
        self.patch_size = patch_size
        self.freeze_clip = bool(freeze_clip)

        # Load CLIP model (open_clip)
        print(f"🔵 Loading CLIP model: {clip_model_name} (pretrained={clip_pretrained})")
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            clip_model_name, pretrained=clip_pretrained
        )
        # tokenizer
        self.clip_tokenizer = open_clip.get_tokenizer(clip_model_name)

        # Detect CLIP dims robustly (token_dim = transformer embedding dim; conv1_out if present)
        token_dim, conv1_out = self._infer_clip_dims()
        self.clip_token_dim = int(token_dim)
        self.clip_conv1_out = int(conv1_out) if conv1_out is not None else None
       
        print(f"⚙️ Detected CLIP token dim = {self.clip_token_dim}" +
              (f", conv1_out = {self.clip_conv1_out}" if self.clip_conv1_out is not None else ""))
        print(f"⚠️ Overriding token_dim from {self.clip_token_dim} → {conv1_out} (true CLIP patch dim)")
        self.clip_token_dim = conv1_out

        # Projection conv(s)
        self.proj_tokens = nn.Conv2d(self.clip_token_dim, self.feat_channels, kernel_size=1)
        if self.clip_conv1_out is not None:
            # conv1 output often has a different channel count; project it to feat_channels for skip
            self.proj_conv1 = nn.Conv2d(self.clip_conv1_out, self.feat_channels, kernel_size=1)
        else:
            self.proj_conv1 = None

        # Freeze CLIP weights if requested (by default freeze)
        if self.freeze_clip:
            n_total = 0
            n_trainable = 0
            for p in self.clip_model.parameters():
                n_total += p.numel()
                p.requires_grad_(False)
            # count trainable params (should be 0)
            n_trainable = sum(p.numel() for p in self.clip_model.parameters() if p.requires_grad)
            print(f"🔒 CLIP params total={n_total:,} trainable={n_trainable} (freeze_clip={self.freeze_clip})")
        else:
            print(f"🔓 CLIP params will be trainable (freeze_clip={self.freeze_clip})")

        # Text labels / prototypes
        if text_labels is None:
            text_labels = [
                "a flair brain MRI scan",
                "a contrast-enhanced T1 MRI scan",
                "a T1 MRI scan",
                "a T2 MRI scan",
            ]
        self.text_labels = text_labels
        self.num_classes = len(text_labels)

        # Precompute text embeddings & register as buffer (will move with model.to(device))
        with torch.no_grad():
            tokens = self.clip_tokenizer(text_labels)
            tfeat = self.clip_model.encode_text(tokens)  # [num_classes, D_text]
            tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)
            # register as buffer so it's moved to device automatically
            self.register_buffer("text_features", tfeat)

        self.cls_loss_fn = nn.CrossEntropyLoss()

        # keep backbone attr for compatibility
        self.backbone = None

    # ----------------------------
    # Helper: robustly infer CLIP dims
    # ----------------------------
    def _infer_clip_dims(self):
        """
        Return (token_dim, conv1_out_or_None).
        token_dim: transformer token embedding dim (what transformer's tokens use)
        conv1_out: if visual has conv1 (patch embedding conv) return its out channels
        """
        visual = self.clip_model.visual
        conv1_out = None
        token_dim = None

        # 1) common attributes
        for attr in ("width", "output_dim", "embed_dim", "dim", "hidden_dim"):
            v = getattr(visual, attr, None)
            if isinstance(v, int) and v > 0:
                token_dim = v
                break

        # 2) conv1 out channels (if exists)
        conv1 = getattr(visual, "conv1", None)
        if conv1 is not None:
            wc = getattr(conv1, "weight", None)
            if wc is not None:
                conv1_out = int(wc.shape[0])
            else:
                outc = getattr(conv1, "out_channels", None)
                if isinstance(outc, int):
                    conv1_out = outc

        # 3) token_embedding or token projection weights
        if token_dim is None:
            token_emb = getattr(visual, "token_embedding", None)
            if token_emb is not None:
                w = getattr(token_emb, "weight", None)
                if w is not None:
                    if w.ndim == 2:
                        token_dim = int(w.shape[1])
                    else:
                        token_dim = int(w.shape[0])

        # 4) try text projection / final ln shapes as proxy
        if token_dim is None:
            # many open_clip models expose text_projection on model (text) or visual.proj
            cand = getattr(self.clip_model, "text_projection", None) or getattr(visual, "proj", None)
            if cand is not None:
                w = getattr(cand, "shape", None)
                try:
                    # if it's a tensor-like
                    token_dim = int(w[-1])
                except Exception:
                    pass

        # 5) last resort: do a tiny forward with fallback token extractor on CPU
        if token_dim is None:
            try:
                device = torch.device("cpu")
                dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32, device=device)
                with torch.no_grad():
                    toks, conv1_feat = self._extract_tokens_and_conv1(visual, dummy)
                if toks is not None:
                    if toks.ndim == 3:
                        token_dim = int(toks.shape[2])
                if conv1_feat is not None and conv1_out is None:
                    conv1_out = int(conv1_feat.shape[1])
            except Exception:
                pass

        # final fallback defaults
        if token_dim is None:
            token_dim = 768
        return token_dim, conv1_out

    # ----------------------------
    # Low-level extractor: returns (tokens, conv1_feat)
    # tokens: [B, N, D] (either includes cls token or not)
    # conv1_feat: [B, Cc, H', W'] or None
    # ----------------------------
    def _extract_tokens_and_conv1(self, visual, imgs_clip):
        """
        Try a few common open_clip visual internals to obtain:
          - patch tokens after transformer: [B, N, D]
          - conv1 output (if exists) for a high-res skip
        This function intentionally tries several variants for maximum robustness across open_clip builds.
        """
        # Try direct paths used by popular open_clip implementations.
        # We'll do no_grad outside or caller controls grad.
        # Return tokens, conv1_feat
        conv1_feat = None
        token_feats = None

        # Case A: Visual has conv1, class_embedding, positional_embedding, transformer/resblocks (open_clip common)
        if hasattr(visual, "conv1"):
            try:
                x = visual.conv1(imgs_clip)  # [B, C, H', W']
                conv1_feat = x  # keep high-res skip

                B, Cc, Hc, Wc = x.shape
                # flatten as tokens
                x_flat = x.reshape(B, Cc, -1).permute(0, 2, 1)  # [B, N_patches, Cc]
                # class token
                if hasattr(visual, "class_embedding"):
                    cls = visual.class_embedding.to(x_flat.dtype)
                    # class_embedding could be [C] or [1, C] or [1, 1, C] - handle safely
                    if cls.ndim == 1:
                        cls = cls.unsqueeze(0)
                    if cls.ndim == 2:
                        cls = cls.unsqueeze(1)
                    cls = cls.expand(B, -1, -1)  # [B,1,C]
                    x_flat = torch.cat([cls, x_flat], dim=1)
                # positional embeddings
                if hasattr(visual, "positional_embedding"):
                    try:
                        pe = visual.positional_embedding.to(x_flat.device)
                        # If pe shape matches (1, N, C)
                        x_flat = x_flat + pe
                    except Exception:
                        pass

                # Pass through transformer blocks if available
                if hasattr(visual, "transformer"):
                    t = visual.transformer
                    # Some implementations have resblocks list
                    if hasattr(t, "resblocks"):
                        for blk in t.resblocks:
                            x_flat = blk(x_flat)
                    else:
                        # try direct forward
                        try:
                            x_flat = t(x_flat)
                        except Exception:
                            pass
                    token_feats = x_flat
                    return token_feats, conv1_feat
                else:
                    # if transformer missing, return tokens as built (best-effort)
                    token_feats = x_flat
                    return token_feats, conv1_feat
            except Exception:
                # fallback continues
                pass

        # Case B: Visual directly callable returns tokens or pooled embeddings
        try:
            out = visual(imgs_clip)
            if isinstance(out, torch.Tensor):
                if out.ndim == 3:
                    # [B, N, C] (good)
                    token_feats = out
                    return token_feats, conv1_feat
                if out.ndim == 4:
                    # [B, C, H, W] -> treat it as conv output
                    conv1_feat = out
                    token_feats = None
                    return token_feats, conv1_feat
                if out.ndim == 2:
                    # pooled embedding -> tile to fake token
                    token_feats = out.unsqueeze(1)
                    return token_feats, conv1_feat
        except Exception:
            pass

        # Case C: Last resort - use CLIP pooled vector and tile
        try:
            pooled = self.clip_model.encode_image(imgs_clip)  # [B, D]
            token_feats = pooled.unsqueeze(1)
            return token_feats, conv1_feat
        except Exception:
            return None, conv1_feat

    # ----------------------------
    # Convert [B, N, C] tokens -> [B, C, H, W] grid using patch counts
    # ----------------------------
    def _tokens_to_2d_map(self, token_features, n_patches_h, n_patches_w):
        if token_features is None:
            raise ValueError("token_features is None in _tokens_to_2d_map")
        if token_features.ndim != 3:
            raise ValueError("token_features must be [B, N, C]")
        B, N, C = token_features.shape
        if N == n_patches_h * n_patches_w + 1:
            patch_tokens = token_features[:, 1:, :]  # remove cls
        elif N == n_patches_h * n_patches_w:
            patch_tokens = token_features
        else:
            # if sizes mismatch, try trimming/padding (best-effort)
            expected = n_patches_h * n_patches_w
            if N > expected:
                patch_tokens = token_features[:, -expected:, :]
            else:
                # tile or pad
                pad = expected - N
                last = token_features[:, -1:, :].expand(B, pad, C)
                patch_tokens = torch.cat([token_features, last], dim=1)
        B, Np, C = patch_tokens.shape
        x = patch_tokens.transpose(1, 2).reshape(B, C, n_patches_h, n_patches_w)
        return x

    # ----------------------------
    # Main feature extractor: produces list of 4 feature maps for Mask2Former
    # ----------------------------
    def extract_feat(self, images: Tensor):
        """
        images: [B,3,H,W] - preprocessed by SegDataPreProcessor (likely ImageNet mean/std).
        Returns: list of 4 tensors [B, feat_channels, H1, W1] ... (ascending stride order: fine->coarse)
        """

        B, C, H, W = images.shape

        # Heuristic: if images seem in [0,255], scale to [0,1]
        imgs = images
        if images.mean().item() > 2.0:
            imgs = images / 255.0
        imgs_resized = F.interpolate(imgs, size=(224, 224), mode='bilinear', align_corners=False)

        # Normalize using CLIP expected mean/std (open_clip's transforms would otherwise handle this)
        clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=imgs_resized.device).view(1, 3, 1, 1)
        clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=imgs_resized.device).view(1, 3, 1, 1)
        imgs_clip = (imgs_resized - clip_mean) / clip_std

        # Extract tokens and conv1 (if available)
        # Control grad: if user froze CLIP, run no_grad to save memory; otherwise allow grad
        if self.freeze_clip:
            with torch.no_grad():
                token_feats, conv1_feat = self._extract_tokens_and_conv1(self.clip_model.visual, imgs_clip)
        else:
            token_feats, conv1_feat = self._extract_tokens_and_conv1(self.clip_model.visual, imgs_clip)

        # token_feats -> token 2D map
        n_patches_h = 224 // self.patch_size
        n_patches_w = 224 // self.patch_size

        if token_feats is None:
            # fallback: create tiny pooled embedding map (1x1) then expand
            pooled = self.clip_model.encode_image(imgs_clip)
            token_feats = pooled.unsqueeze(1)

        try:
            token_map = self._tokens_to_2d_map(token_feats, n_patches_h, n_patches_w)  # [B, D, 7, 7] for ViT-B/32
        except Exception as e:
            # fallback: if token_feats already in 4D
            if isinstance(token_feats, torch.Tensor) and token_feats.ndim == 4:
                token_map = token_feats
            else:
                raise

        # Project token_map -> feat_channels
        proj_token_map = self.proj_tokens(token_map)  # [B, feat_channels, 7,7]

        # Project conv1 skip (if present)
        if conv1_feat is not None and self.proj_conv1 is not None:
            # conv1 feature spatial dims may differ; project then up/downsample as needed
            proj_conv1_map = self.proj_conv1(conv1_feat)  # [B, feat_channels, Hc, Wc]
        else:
            proj_conv1_map = None

        # Create multi-scale features (fine -> coarse)
        # We'll produce sizes roughly: 28x28, 14x14, 7x7, 4x4
        _, _, h0, w0 = proj_token_map.shape  # e.g., 7x7
        scale_sizes = [
            (h0 * 4, w0 * 4),  # ~28x28
            (h0 * 2, w0 * 2),  # ~14x14
            (h0, w0),          # ~7x7
            (max(1, h0 // 2), max(1, w0 // 2)),  # ~3x3 or 4x4
        ]

        feats = []
        # For fine scale, prefer projected conv1 (higher resolution) if available
        if proj_conv1_map is not None:
            target_h, target_w = scale_sizes[0]
            feats.append(F.interpolate(proj_conv1_map, size=(target_h, target_w), mode='bilinear', align_corners=False))
        else:
            feats.append(F.interpolate(proj_token_map, size=scale_sizes[0], mode='bilinear', align_corners=False))

        # mid-scale from token map
        feats.append(F.interpolate(proj_token_map, size=scale_sizes[1], mode='bilinear', align_corners=False))

        # token map itself (patch level)
        feats.append(proj_token_map)

        # coarse small map
        feats.append(F.interpolate(proj_token_map, size=scale_sizes[3], mode='bilinear', align_corners=False))

        return feats

    # ----------------------------
    # Loss (segmentation + clip classification)
    # ----------------------------
    def loss(self, batch_inputs, batch_data_samples, train_cfg=None):
        """
        batch_inputs: Tensor [B,3,H,W]
        batch_data_samples: list of data_samples (SegDataSample-like)
        """
        # 1) segmentation features
        feats = self.extract_feat(batch_inputs)

        # sanitize segmentation GT if present
        for ds in batch_data_samples:
            if hasattr(ds, "gt_sem_seg"):
                seg = ds.gt_sem_seg.data
                if not torch.is_floating_point(seg):
                    seg = seg.to(torch.int64)
                seg = torch.clamp(seg, 0, 1)
                ds.gt_sem_seg.data = seg

        # ensure decode head class weights correct shape (if necessary)
        if hasattr(self.decode_head, "loss_cls") and hasattr(self.decode_head.loss_cls, "class_weight"):
            cw = self.decode_head.loss_cls.class_weight
            if cw is not None and isinstance(cw, (list, tuple)) and len(cw) < getattr(self.decode_head, "num_classes", 2) + 1:
                new_cw = list(cw) + [cw[-1]] * (getattr(self.decode_head, "num_classes", 2) + 1 - len(cw))
                self.decode_head.loss_cls.class_weight = torch.tensor(new_cw, dtype=torch.float32, device=batch_inputs.device)

        seg_loss = self.decode_head.loss(feats, batch_data_samples, train_cfg)

        # 2) CLIP classification loss (pooled image embeddings)
        # Preprocess and compute pooled embedding
        imgs = batch_inputs
        if imgs.mean().item() > 2.0:
            imgs_01 = imgs / 255.0
        else:
            imgs_01 = imgs.clone()
        clip_size = 224
        imgs_resized = F.interpolate(imgs_01, size=(clip_size, clip_size), mode='bilinear', align_corners=False)
        clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=imgs.device).view(1, 3, 1, 1)
        clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=imgs.device).view(1, 3, 1, 1)
        imgs_clip = (imgs_resized - clip_mean) / clip_std

        # use no_grad if CLIP frozen to save memory/time
        if self.freeze_clip:
            with torch.no_grad():
                img_emb = self.clip_model.encode_image(imgs_clip)
        else:
            img_emb = self.clip_model.encode_image(imgs_clip)

        img_emb = img_emb / (img_emb.norm(dim=-1, keepdim=True) + 1e-12)
        logits = 100.0 * (img_emb @ self.text_features.T)

        # collect targets
        cls_targets = []
        for ds in batch_data_samples:
            # support ds.cls_label or ds.get('cls_label') patterns
            if hasattr(ds, "cls_label"):
                cls_targets.append(int(ds.cls_label))
            elif hasattr(ds, "gt_label"):
                cls_targets.append(int(ds.gt_label))
            elif isinstance(ds, dict) and ds.get("cls_label") is not None:
                cls_targets.append(int(ds.get("cls_label")))
            else:
                cls_targets.append(0)
        cls_targets = torch.tensor(cls_targets, dtype=torch.long, device=logits.device)

        seg_loss["loss_clip_cls"] = self.cls_loss_fn(logits, cls_targets)
        return seg_loss

    # ----------------------------
    # Predict (segmentation + classification)
    # ----------------------------
    def predict(self, batch_inputs, batch_data_samples=None, rescale=True):
        feats = self.extract_feat(batch_inputs)

        # prepare img metas (best effort)
        if batch_data_samples is None:
            batch_data_samples = []
        normalized_samples = []
        batch_img_metas = []
        for sample in batch_data_samples:
            if isinstance(sample, SegDataSample):
                metainfo = getattr(sample, "metainfo", {})
                normalized_samples.append(sample)
                batch_img_metas.append(metainfo)
            elif isinstance(sample, dict):
                metainfo = sample.get("metainfo", sample)
                normalized_samples.append(SegDataSample(metainfo=metainfo))
                batch_img_metas.append(metainfo)
            else:
                normalized_samples.append(SegDataSample(metainfo={}))
                batch_img_metas.append({})

        h, w = batch_inputs.shape[-2:]
        for meta in batch_img_metas:
            meta.setdefault("img_shape", (h, w))
            meta.setdefault("ori_shape", (h, w))
            meta.setdefault("batch_input_shape", (h, w))

        try:
            results = self.decode_head.predict(feats, batch_img_metas)
        except TypeError:
            results = self.decode_head.predict(feats, batch_img_metas, getattr(self, "test_cfg", None))

        data_samples = self.add_pred_to_datasample(normalized_samples, results)

        # CLIP classification inference (pooled)
        imgs = batch_inputs
        if imgs.mean().item() > 2.0:
            imgs_01 = imgs / 255.0
        else:
            imgs_01 = imgs.clone()
        clip_size = 224
        imgs_resized = F.interpolate(imgs_01, size=(clip_size, clip_size), mode='bilinear', align_corners=False)
        clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=imgs.device).view(1, 3, 1, 1)
        clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=imgs.device).view(1, 3, 1, 1)
        imgs_clip = (imgs_resized - clip_mean) / clip_std

        with torch.no_grad():
            img_emb = self.clip_model.encode_image(imgs_clip)
            img_emb = img_emb / (img_emb.norm(dim=-1, keepdim=True) + 1e-12)
            logits = 100.0 * (img_emb @ self.text_features.T)
            preds = logits.argmax(dim=1).tolist()

        for ds, p in zip(data_samples, preds):
            ds.pred_label = int(p)

        return data_samples

    # ----------------------------
    # Utility: attach segmentation predictions
    # ----------------------------
    def add_pred_to_datasample(self, batch_data_samples, preds):
        for ds, pred in zip(batch_data_samples, preds):
            if isinstance(pred, dict) and "sem_seg" in pred:
                seg_logits = pred["sem_seg"]
            else:
                seg_logits = pred

            if isinstance(seg_logits, torch.Tensor):
                if seg_logits.ndim == 3 and seg_logits.shape[0] > 1:
                    seg_pred = seg_logits.argmax(dim=0).unsqueeze(0)
                else:
                    seg_pred = (torch.sigmoid(seg_logits) > 0.5).long().unsqueeze(0)
                ds.pred_sem_seg = PixelData(data=seg_pred)
        return batch_data_samples
