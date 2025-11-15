# infer_segmentation.py
import torch
from torchvision.models.segmentation import fcn_resnet50
from torchvision import transforms
from PIL import Image

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = fcn_resnet50(num_classes=1)
# model.load_state_dict(torch.load("checkpoints/epoch_5_full_model.pth"))
model = torch.load("InferenceModel/epoch_30.pth")
model.to(device).eval()

# Load new image
img = Image.open("testImage.jpg").convert("RGB")
transform = transforms.Compose([transforms.ToTensor()])
img = transform(img).unsqueeze(0).to(device)  # add batch dim

# Predict mask
with torch.no_grad():
    output = model(img)["out"]
pred_mask = torch.sigmoid(output).cpu().squeeze().numpy()

# Save mask
from matplotlib import pyplot as plt
plt.imsave("predicted_mask.png", pred_mask, cmap="gray")
print("✅ Mask saved as predicted_mask.png")
