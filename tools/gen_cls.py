# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import copy
import os
import os.path as osp
import glob
from typing import List, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

import mmengine
from mmengine import MMLogger
from mmengine.config import Config, DictAction
from mmengine.dist import get_dist_info

from mmdet.registry import MODELS, DATASETS
from mmdet.utils import setup_cache_size_limit_of_dynamo

# Ensure custom modules register
import seg.datasets
import seg.models


class DAVISImageDataset(Dataset):
    """Loads all images from DAVIS JPEGImages/480p for feature extraction."""
    def __init__(self, image_root):
        self.image_paths = sorted(glob.glob(f"{image_root}/*/*.jpg")) + sorted(glob.glob(f"{image_root}/*/*.png"))
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),  # ResNet input
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img, path


def parse_args():
    parser = argparse.ArgumentParser(description='Generate image feature embeddings using ResNet')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--checkpoint', default=None, help='checkpoint file')
    parser.add_argument('--work-dir', help='directory to save outputs')
    parser.add_argument('--out', type=str, default='resnet_davis_features.pth',
                        help='output file for extracted features')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'],
                        default='none', help='job launcher')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--image-root', type=str, default='data/DAVIS/JPEGImages/480p',
                        help='path to DAVIS images (480p)')
    parser.add_argument('--local-rank', '--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def main():
    args = parse_args()

    setup_cache_size_limit_of_dynamo()
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    cfg.load_from = args.checkpoint

    logger = MMLogger.get_instance('gen_cls')
    logger.info('Building model backbone...')

    # Build ResNet model
    model = MODELS.build(cfg.model.backbone)
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    logger.info('Model loaded successfully.')

    # Dataset & DataLoader
    dataset = DAVISImageDataset(args.image_root)
    dataloader = DataLoader(dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)

    logger.info(f'Found {len(dataset)} images in {args.image_root}')

    features = []
    image_paths = []

    with torch.no_grad():
        for imgs, paths in dataloader:
            imgs = imgs.to(device)
            feats = model(imgs)

            # ✅ Handle tuple outputs (common for ResNet / Swin backbones)
            if isinstance(feats, (tuple, list)):
                feats = feats[-1]  # Use last feature map

            # Move to CPU
            feats = feats.to('cpu')

            # Store features and paths
            features.append(feats)
            image_paths.extend(paths)

    features = torch.cat(features, dim=0)
    logger.info(f"Extracted features: {features.shape}")

    # Save output
    save_dir = osp.dirname(args.out)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    torch.save({
        'features': features,
        'paths': image_paths
    }, args.out)

    logger.info(f"✅ Saved extracted features to: {args.out}")
    print(f"✅ Feature extraction complete! Saved {features.shape[0]} features to {args.out}")


if __name__ == '__main__':
    main()
