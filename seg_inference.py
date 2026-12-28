import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import sys

# =========================
# CONFIG
# =========================
MODEL_PATH = "segmentation_model.pth"
IMG_SIZE = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# MODEL (same as training)
# =========================
class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        def C(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.ReLU()
            )

        self.enc1 = C(3, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = C(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = C(128, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec2 = C(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec1 = C(128, 64)

        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))

        b = self.bottleneck(self.pool2(e2))

        d2 = self.up2(b)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return torch.sigmoid(self.out(d1))

# =========================
# LOAD MODEL
# =========================
model = UNet().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

print("Model loaded!")

# =========================
# TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# =========================
# INPUT IMAGE
# =========================
if len(sys.argv) < 2:
    print("Usage: python seg_inference.py <image_path>")
    exit()

img_path = sys.argv[1]

image = Image.open(img_path).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(DEVICE)

# =========================
# INFERENCE
# =========================
with torch.no_grad():
    pred = model(input_tensor)

# Move to CPU
pred = pred.cpu()[0, 0]   # shape: H x W

# =========================
# THRESHOLD (important)
# =========================
mask = (pred > 0.1).float()

# =========================
# VISUALIZATION
# =========================
img_vis = input_tensor.cpu()[0].permute(1, 2, 0)

fig, axs = plt.subplots(1, 3, figsize=(12, 4))

# Original
axs[0].imshow(img_vis)
axs[0].set_title("Original")

# Predicted mask
axs[1].imshow(mask, cmap="gray")
axs[1].set_title("Predicted Mask")

# Overlay
axs[2].imshow(img_vis)
axs[2].imshow(mask, cmap="jet", alpha=0.5)
axs[2].set_title("Overlay")

for ax in axs:
    ax.axis("off")

plt.tight_layout()
plt.show()