# feature_extraction.py
import os
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

class BraTSImageDataset(Dataset):
    def __init__(self, root_dir):
        self.image_paths = []
        for modality in ["flair", "t1", "t1ce", "t2"]:
            folder = os.path.join(root_dir, modality, "training", "tumor")
            for f in os.listdir(folder):
                if f.endswith((".jpg", ".png")):
                    self.image_paths.append(os.path.join(folder, f))
        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406],
                                 std=[0.229,0.224,0.225])
        ])
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img), self.image_paths[idx]

# --- MAIN ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = BraTSImageDataset("data/BraTSData")
loader = DataLoader(dataset, batch_size=8, shuffle=False)

model = models.resnet50(pretrained=True)
model = torch.nn.Sequential(*list(model.children())[:-1])  # Remove classifier
model.to(device).eval()

features, paths = [], []
with torch.no_grad():
    for imgs, img_paths in loader:
        imgs = imgs.to(device)
        feats = model(imgs).squeeze(-1).squeeze(-1)
        features.append(feats.cpu())
        paths.extend(img_paths)

features = torch.cat(features, dim=0)
torch.save({"features": features, "paths": paths}, "brats_features.pth")
print(f"Saved features for {len(paths)} images")
