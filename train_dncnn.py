import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import time

torch.set_float32_matmul_precision("high")

# ==========================
# DEVICE
# ==========================

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)

# ==========================
# HYPERPARAMETERS
# ==========================

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-3

# ==========================
# DATASET
# ==========================

class DnCNNDataset(Dataset):

    def __init__(self, attacked_dir, noise_dir):
        self.attacked_dir = attacked_dir
        self.noise_dir = noise_dir
        self.files = sorted(os.listdir(attacked_dir))

        print("Loading dataset into RAM...")

        self.attacked_data = []
        self.noise_data = []

        for i, filename in enumerate(self.files):

            attacked = torch.load(
                os.path.join(attacked_dir, filename),
                weights_only=False
            ).squeeze(0).float()

            noise = torch.load(
                os.path.join(noise_dir, filename),
                weights_only=False
            ).squeeze(0).float()

            self.attacked_data.append(attacked.detach())
            self.noise_data.append(noise.detach())

            if (i + 1) % 1000 == 0:
                print(f"Loaded {i + 1}/{len(self.files)} samples")

        print("Dataset cached in RAM.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return (
            self.attacked_data[idx],
            self.noise_data[idx]
        )

# ==========================
# DNCNN MODEL
# ==========================

class DnCNN(nn.Module):

    def __init__(self, depth=17, channels=64, image_channels=3):
        super().__init__()

        layers = []

        layers.append(
            nn.Conv2d(image_channels, channels, 3, padding=1)
        )
        layers.append(nn.ReLU(inplace=True))

        for _ in range(depth - 2):
            layers.append(
                nn.Conv2d(channels, channels, 3, padding=1)
            )
            layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))

        layers.append(
            nn.Conv2d(channels, image_channels, 3, padding=1)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

# ==========================
# DATA LOADER
# ==========================

dataset = DnCNNDataset(
    attacked_dir="dncnn_dataset/attacked",
    noise_dir="dncnn_dataset/noise"
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

print("Dataset Size:", len(dataset))

# ==========================
# MODEL
# ==========================

model = DnCNN().to(device)
print(f"DnCNN Parameters: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=3,
    gamma=0.1
)

# ==========================
# TRAINING LOOP
# ==========================

print("\nStarting DnCNN Training...\n")
training_start_time = time.time()

for epoch in range(EPOCHS):
    epoch_start_time = time.time()

    model.train()

    running_loss = 0.0

    for batch_idx, (attacked, noise) in enumerate(loader):

        attacked = attacked.to(device)
        noise = noise.to(device)

        optimizer.zero_grad()

        predicted_noise = model(attacked)

        loss = criterion(
            predicted_noise,
            noise
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        if batch_idx % 50 == 0:
            elapsed = time.time() - epoch_start_time
            batches_done = batch_idx + 1
            avg_batch_time = elapsed / batches_done
            remaining_batches = len(loader) - batches_done
            eta_epoch = avg_batch_time * remaining_batches

            print(
                f"Epoch {epoch+1}/{EPOCHS} | Batch {batches_done}/{len(loader)} | Loss {loss.item():.6f} | ETA Epoch: {eta_epoch/60:.1f} min"
            )

    avg_loss = running_loss / len(loader)

    epoch_time = time.time() - epoch_start_time
    remaining_epochs = EPOCHS - (epoch + 1)
    eta_total = epoch_time * remaining_epochs

    scheduler.step()

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.6f} | LR: {scheduler.get_last_lr()[0]:.6f} | Time: {epoch_time:.1f}s | Remaining: {eta_total/60:.1f} min"
    )

# ==========================
# SAVE MODEL
# ==========================

os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/dncnn.pth"
)

total_training_time = time.time() - training_start_time

print("\nTraining Complete!")
print(f"Total Training Time: {total_training_time/60:.2f} minutes")
print("Saved: models/dncnn.pth")