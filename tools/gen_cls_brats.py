# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import glob
from typing import List

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

import mmengine
from mmengine import MMLogger
from mmengine.config import Config

from mmdet.registry import MODELS
from mmdet.utils import setup_cache_size_limit_of_dynamo

# Ensure custom modules register
import seg.datasets
import seg.models


class BraTSImageDataset(Dataset):
    """
    Loads all MRI slices (as images) from BraTSData folder.
    Expected structure:
      data/BraTSData/
        flair/training/{normal, seg, tumor}
        t1/training/{normal, seg, tumor}
        t1ce/training/{normal, seg, tumor}
        t2/training/{normal, seg, tumor}
    """
    def __init__(self, root_dir):
        self.image_paths = []
        modalities = ["flair", "t1", "t1ce", "t2"]

        for modality in modalities:
            modality_path = os.path.join(root_dir, modality, "training")
            for subfolder in ["normal", "seg", "tumor"]:
                img_folder = os.path.join(modality_path, subfolder)
                self.image_paths += sorted(
                    glob.glob(f"{img_folder}/*.jpg") +
                    glob.glob(f"{img_folder}/*.png")
                )

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),  # For ResNet input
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
    parser = argparse.ArgumentParser(description='Generate BraTS MRI feature embeddings using ResNet')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--checkpoint', default=None, help='checkpoint file')
    parser.add_argument('--work-dir', help='directory to save outputs')
    parser.add_argument('--out', type=str, default='resnet_brats_features.pth',
                        help='output file for extracted features')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'],
                        default='none', help='job launcher')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--image-root', type=str, default='data/BraTSData',
                        help='path to BraTSData root')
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
        cfg.work_dir = os.path.join('./work_dirs',
                                    os.path.splitext(os.path.basename(args.config))[0])

    cfg.load_from = args.checkpoint

    logger = MMLogger.get_instance('gen_cls')
    logger.info('Building model backbone...')

    # Build model backbone (e.g., ResNet50)
    model = MODELS.build(cfg.model.backbone)
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    logger.info('Model loaded successfully.')

    # Dataset & DataLoader
    dataset = BraTSImageDataset(args.image_root)
    dataloader = DataLoader(dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4)
    logger.info(f'Found {len(dataset)} images in {args.image_root}')

    features = []
    image_paths = []

    with torch.no_grad():
        for imgs, paths in dataloader:
            imgs = imgs.to(device)
            feats = model(imgs)

            # Handle tuple/list output (for backbones like ResNet)
            if isinstance(feats, (tuple, list)):
                feats = feats[-1]

            feats = feats.to('cpu')
            features.append(feats)
            image_paths.extend(paths)

    features = torch.cat(features, dim=0)
    logger.info(f"Extracted features: {features.shape}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({'features': features, 'paths': image_paths}, args.out)

    logger.info(f"✅ Saved extracted features to: {args.out}")
    print(f"✅ Feature extraction complete! Saved {features.shape[0]} features to {args.out}")


if __name__ == '__main__':
    main()
