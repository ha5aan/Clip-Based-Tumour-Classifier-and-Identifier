import os
from torch.utils.data import Dataset
from PIL import Image
import torch
from torchvision import transforms

from torchvision import transforms

class BraTSDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.image_paths = []
        self.mask_paths = []
        self.transform = transform

        modalities = ["flair", "t1", "t1ce", "t2"]
        for modality in modalities:
            img_dir = os.path.join(root_dir, modality, "training", "tumor")
            mask_dir = os.path.join(root_dir, modality, "training", "seg")

            for f in sorted(os.listdir(img_dir)):
                if f.endswith(".jpg") or f.endswith(".jpeg"):
                    self.image_paths.append(os.path.join(img_dir, f))

                    mask_file = os.path.splitext(f)[0] + ".png"
                    mask_path = os.path.join(mask_dir, mask_file)

                    if os.path.exists(mask_path):
                        self.mask_paths.append(mask_path)
                    else:
                        raise FileNotFoundError(f"Mask not found: {mask_path}")

        # Transform: convert PIL Images to tensors
        if self.transform is None:
            self.transform = transforms.ToTensor()  # Converts to torch.Tensor and scales [0,1]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        from PIL import Image
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        img = Image.open(img_path).convert("L")  # grayscale
        mask = Image.open(mask_path).convert("L")  # grayscale

        img = self.transform(img)
        mask = self.transform(mask)
        img = img.repeat(3, 1, 1)

        return img, mask
