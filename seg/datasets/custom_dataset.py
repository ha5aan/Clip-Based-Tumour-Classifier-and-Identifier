"""
Custom BraTS Dataset for MMSeg + Classification
------------------------------------------------
This dataset supports both segmentation masks and optional classification labels.
It is compatible with the MMSeg BaseSegDataset class and MMEngine registry.

Expected folder structure:
data/BraTS_MMSeg/
    images/
        train/
        val/
    annotations/
        train/
        val/
Optional CSV file (if classification is used):
    data/BraTS_MMSeg/labels.csv  -> columns: filename,label
"""

import os
import cv2
import numpy as np
import pandas as pd
from mmseg.datasets import BaseSegDataset
from mmengine.registry import DATASETS as MMENGINE_DATASETS
import os, sys

@MMENGINE_DATASETS.register_module(force=True)
class CustomDataset(BaseSegDataset):
    METAINFO = dict(
        classes=('background', 'tumor'),
        palette=[[0, 0, 0], [255, 0, 0]]
    )

    def __init__(self, max_samples=None, labels_csv=None, **kwargs):
        """
        Args:
            max_samples (int, optional): Limit dataset for debugging/speed.
            labels_csv (str, optional): Path to CSV with classification labels (filename,label).
            kwargs: Passed to BaseSegDataset (img_suffix, seg_map_suffix, etc.).
        """
        self.max_samples = max_samples
        self.labels_csv = labels_csv
        self.labels_dict = {}

        if 'labels_csv' in kwargs:
            kwargs.pop('labels_csv')
        # Load classification labels if available
        if labels_csv and os.path.exists(labels_csv):
            df = pd.read_csv(labels_csv)
            self.labels_dict = dict(zip(df['filename'], df['label']))
            print(f"✅ Loaded {len(self.labels_dict)} classification labels from CSV.")
        elif labels_csv:
            print(f"⚠️ Warning: labels_csv file not found: {labels_csv}")

        super().__init__(img_suffix='.jpg', seg_map_suffix='.png', lazy_init=True, **kwargs)
        # super().__init__(img_suffix='.png', seg_map_suffix='.png', lazy_init=True, **kwargs)
        self.full_init()

    def load_data_list(self):
        """Load image-mask pairs, limit if max_samples set."""
        data_list = super().load_data_list()
        if self.max_samples is not None:
            data_list = data_list[:self.max_samples]
        print(f"✅ Loaded {len(data_list)} image–mask pairs (limited dataset)")
        return data_list

    def get_seg_map_by_index(self, index):
        seg_path = self.data_list[index]["seg_map_path"]
        mask = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"❌ Missing mask file: {seg_path}")

        # ✅ Convert all positive values to 1 (tumor), keep background as 0
        mask = np.where(mask > 0, 1, 0).astype(np.uint8)

        # ✅ Sanity check print
        if index < 5:
            print(f"🧩 Mask[{index}] unique: {np.unique(mask)}")

        return mask



    def get_data_info(self, index):
        """Attach classification label to each image."""
        data_info = super().get_data_info(index)
        img_filename = os.path.basename(data_info['img_path'])

        # ✅ try to find class label from CSV
        cls_label = self.labels_dict.get(img_filename)

        # ✅ if not in CSV, auto-detect from filename prefix
        if cls_label is None:
            modality = None
            for mod, label in {'flair': 0, 't1ce': 1, 't1': 2, 't2': 3}.items():
                if img_filename.lower().startswith(mod):
                    modality = mod
                    cls_label = label
                    break
            if cls_label is None:
                cls_label = 0  # default background class

        # attach to data sample
        data_info['data_samples'] = {'cls_label': cls_label}
        return data_info