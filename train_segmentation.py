import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import random

# =========================
# CONFIG
# =========================
DATA_DIR = r"C:\Users\Cognex1\Downloads\img_all_ok\scratchdent\toannotate"
MASK_DIR = os.path.join(DATA_DIR, "masks")

IMG_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# DATASET
# =========================
class SegDataset(Dataset):
    def __init__(self):
        self.images = []

        for f in os.listdir(DATA_DIR):
            if f.endswith((".bmp", ".png", ".jpg")):
                mask_path = os.path.join(MASK_DIR, f.replace(".bmp", ".png"))
                if os.path.exists(mask_path):
                    self.images.append(f)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img = Image.open(os.path.join(DATA_DIR, img_name)).convert("RGB")
        mask = Image.open(os.path.join(MASK_DIR, img_name.replace(".bmp", ".png")))

        # Resize
        img = img.resize((IMG_SIZE, IMG_SIZE))
        mask = mask.resize((IMG_SIZE, IMG_SIZE))

        # Augmentation (same for both)
        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

        # To tensor
        img = transforms.ToTensor()(img)
        mask = transforms.ToTensor()(mask)

        # Binary mask
        mask = (mask > 0).float()

        return img, mask

dataset = SegDataset()
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

print("Dataset size:", len(dataset))

# =========================
# MODEL (U-Net)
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

model = UNet().to(DEVICE)

# =========================
# LOSS FUNCTIONS
# =========================
def dice_loss(pred, target):
    smooth = 1.
    intersection = (pred * target).sum()
    return 1 - ((2. * intersection + smooth) /
                (pred.sum() + target.sum() + smooth))

bce = nn.BCELoss()

def combined_loss(pred, target):
    return bce(pred, target) + dice_loss(pred, target)

# =========================
# OPTIMIZER
# =========================
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# =========================
# TRAINING LOOP
# =========================
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for imgs, masks in loader:
        imgs = imgs.to(DEVICE)
        img = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)(img)
        masks = masks.to(DEVICE)

        preds = model(imgs)

        loss = combined_loss(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(loader):.4f}")

# =========================
# SAVE MODEL
# =========================
torch.save(model.state_dict(), "segmentation_model.pth")
print("Model saved!")