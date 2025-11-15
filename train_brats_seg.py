import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from torchvision import transforms
from torchvision.models.segmentation import fcn_resnet50
from seg.datasets.brats_dataset import BraTSDataset
from torch.multiprocessing import freeze_support

# Dice score function
def dice_score(pred, target, eps=1e-6):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    target = target.float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    dice = (2 * intersection + eps) / (union + eps)
    return dice.item()

# Pixel accuracy
def pixel_accuracy(pred, target):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    correct = (pred == target).sum()
    total = target.numel()
    return (correct.float() / total).item()

def main():
    # ----------------------------
    # Paths and settings
    # ----------------------------
    data_dir = "data/BraTSData"
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    batch_size = 4
    num_epochs = 10
    learning_rate = 1e-4
    val_split = 0.2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----------------------------
    # Dataset
    # ----------------------------
    transform = transforms.ToTensor()
    dataset = BraTSDataset(data_dir, transform=transform)

    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    print(f"Total images: {len(dataset)}")
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # ----------------------------
    # Model
    # ----------------------------
    model = fcn_resnet50(num_classes=1)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # ----------------------------
    # Training loop
    # ----------------------------
    for epoch in range(num_epochs):
        # Training
        model.train()
        running_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Training", ncols=100)
        for imgs, masks in train_bar:
            imgs, masks = imgs.to(device), masks.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)["out"]
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            train_bar.set_postfix({"Train Loss": f"{loss.item():.4f}"})

        avg_train_loss = running_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        val_acc = 0.0
        val_bar = tqdm(val_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Validation", ncols=100)
        with torch.no_grad():
            for imgs, masks in val_bar:
                imgs, masks = imgs.to(device), masks.to(device)
                outputs = model(imgs)["out"]
                loss = criterion(outputs, masks)
                val_loss += loss.item()

                val_dice += dice_score(outputs, masks)
                val_acc += pixel_accuracy(outputs, masks)

                val_bar.set_postfix({
                    "Val Loss": f"{loss.item():.4f}",
                    "Dice": f"{dice_score(outputs, masks):.4f}",
                    "Acc": f"{pixel_accuracy(outputs, masks):.4f}"
                })

        avg_val_loss = val_loss / len(val_loader)
        avg_val_dice = val_dice / len(val_loader)
        avg_val_acc = val_acc / len(val_loader)

        print(f"\n✅ Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
              f"Dice: {avg_val_dice:.4f} | Acc: {avg_val_acc:.4f}")

        # Save state_dict checkpoint
        ckpt_path = os.path.join(checkpoint_dir, f"epoch_{epoch+1}_state_dict.pth")
        torch.save(model.state_dict(), ckpt_path)

        # Save full model (can load without redefining architecture)
        full_model_path = os.path.join(checkpoint_dir, f"epoch_{epoch+1}_full_model.pth")
        torch.save(model, full_model_path)

        print(f"💾 Saved checkpoints:\n - state_dict: {ckpt_path}\n - full_model: {full_model_path}\n")
# Save full model (architecture + weights)
    full_model_path = os.path.join(checkpoint_dir, f"brats_seg_model.pth")
    torch.save(model, full_model_path)
    print(f"💾 Full model saved: {full_model_path}")


if __name__ == "__main__":
    freeze_support()  # Required for Windows
    main()
