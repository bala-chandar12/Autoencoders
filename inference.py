import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import sys
import torch.nn.functional as F

# =========================
# CONFIG
# =========================
MODEL_PATH = "autoencoder.pth"
IMG_SIZE = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOPK_PERCENT = 0.01   # top 1%

# =========================
# MODEL (same as training)
# =========================
class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

# =========================
# LOAD MODEL
# =========================
model = AutoEncoder().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

print("Model loaded!")

# =========================
# TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

# =========================
# INPUT IMAGE
# =========================
if len(sys.argv) < 2:
    print("Usage: python inference.py <image_path>")
    exit()

img_path = sys.argv[1]

image = Image.open(img_path).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(DEVICE)

# =========================
# INFERENCE
# =========================
with torch.no_grad():
    recon = model(input_tensor)

# Move to CPU
input_tensor = input_tensor.cpu()
recon = recon.cpu()

# =========================
# ANOMALY MAP (pixel)
# =========================
error_map = torch.abs(input_tensor - recon)

# =========================
# BACKGROUND MASK
# =========================
mask = input_tensor.mean(dim=1, keepdim=True) > 0.1
error_map = error_map * mask

# =========================
# SMOOTHING
# =========================
error_map = F.avg_pool2d(error_map, kernel_size=5, stride=1, padding=2)

# =========================
# TOP-K SCORE (robust)
# =========================
flat = error_map.view(-1)
k = int(len(flat) * TOPK_PERCENT)
topk_vals = torch.topk(flat, k).values

topk_score = topk_vals.mean().item()

# =========================
# FEATURE-LEVEL ANOMALY (optional but powerful)
# =========================
with torch.no_grad():
    z1 = model.encoder(input_tensor.to(DEVICE))
    z2 = model.encoder(recon.to(DEVICE))

feature_error = torch.abs(z1 - z2).mean().item()

print(f"Top-{int(TOPK_PERCENT*100)}% anomaly score: {topk_score:.6f}")
print(f"Feature anomaly score      : {feature_error:.6f}")

# =========================
# VISUALIZATION
# =========================
error_vis = error_map[0].mean(0)

fig, axs = plt.subplots(1, 4, figsize=(16, 4))

axs[0].imshow(input_tensor[0].permute(1, 2, 0))
axs[0].set_title("Original")

axs[1].imshow(recon[0].permute(1, 2, 0))
axs[1].set_title("Reconstruction")

axs[2].imshow(error_vis, cmap="hot")
axs[2].set_title("Anomaly Map")

# Overlay heatmap
axs[3].imshow(input_tensor[0].permute(1, 2, 0))
axs[3].imshow(error_vis, cmap="jet", alpha=0.5)
axs[3].set_title("Overlay")

for ax in axs:
    ax.axis("off")

plt.tight_layout()
plt.show()