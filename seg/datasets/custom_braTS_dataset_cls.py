# seg/datasets/custom_dataset_cls.py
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
        self.max_samples = max_samples
        self.labels_csv = labels_csv
        self.labels_dict = {}
        
        if labels_csv and os.path.exists(labels_csv):
            df = pd.read_csv(labels_csv)
            self.labels_dict = dict(zip(df['filename'], df['label']))
            print(f"✅ Loaded {len(self.labels_dict)} classification labels from CSV.")
        elif labels_csv:
            print(f"⚠️ Warning: labels_csv not found: {labels_csv}")

        super().__init__(img_suffix='.jpg', seg_map_suffix='.jpg', lazy_init=True, **kwargs)
        self.full_init()

    def load_data_list(self):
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
        mask = np.where(mask > 0, 1, 0).astype(np.uint8)
        return mask

    def get_data_info(self, index):
        data_info = super().get_data_info(index)
        img_filename = os.path.basename(data_info['img_path'])
        cls_label = self.labels_dict.get(img_filename, 0)
        data_info['data_samples'] = {'cls_label': cls_label}
        return data_info
