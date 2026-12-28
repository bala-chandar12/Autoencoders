import os
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
DATA_DIR = r"C:\Users\Cognex1\Downloads\img_all_ok\img_ok"
IMG_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 50
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# DATASET
# =========================
class ImageDataset(Dataset):
    def __init__(self, folder, transform=None):
        self.paths = [os.path.join(folder, f) for f in os.listdir(folder)]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

dataset = ImageDataset(DATA_DIR, transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# =========================
# MODEL (Autoencoder)
# =========================
class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),  # 256 -> 128
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), # 128 -> 64
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1), # 64 -> 32
            nn.ReLU(),
            nn.Conv2d(256, 512, 4, 2, 1), # 32 -> 16
            nn.ReLU(),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1), # 16 -> 32
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), # 32 -> 64
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), # 64 -> 128
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1), # 128 -> 256
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

model = AutoEncoder().to(DEVICE)

# =========================
# TRAINING
# =========================
optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.L1Loss()

def add_noise(x):
    noise = torch.randn_like(x) * 0.1
    return torch.clamp(x + noise, 0., 1.)

print("Training on:", DEVICE)

for epoch in range(EPOCHS):
    total_loss = 0

    for imgs in dataloader:
        imgs = imgs.to(DEVICE)

        noisy = add_noise(imgs)

        recon = model(noisy)
        loss = criterion(recon, imgs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(dataloader):.4f}")

# Save model
torch.save(model.state_dict(), "autoencoder.pth")
print("Model saved as autoencoder.pth")

# =========================
# TEST / VISUALIZATION
# =========================
model.eval()

sample = next(iter(dataloader))[0:1].to(DEVICE)

with torch.no_grad():
    recon = model(sample)

# Move to CPU
sample = sample.cpu()
recon = recon.cpu()

# Anomaly map
error_map = torch.abs(sample - recon)

# Plot
fig, axs = plt.subplots(1, 3, figsize=(12, 4))

axs[0].imshow(sample[0].permute(1, 2, 0))
axs[0].set_title("Original")

axs[1].imshow(recon[0].permute(1, 2, 0))
axs[1].set_title("Reconstruction")

axs[2].imshow(error_map[0].mean(0), cmap="hot")
axs[2].set_title("Anomaly Map")

for ax in axs:
    ax.axis("off")

plt.show()