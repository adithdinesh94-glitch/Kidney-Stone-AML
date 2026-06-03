import os
import torch
import torch.nn as nn

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ==========================
# DEVICE
# ==========================

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)

# ==========================
# SETTINGS
# ==========================

EPSILON = 0.30

# ==========================
# OUTPUT FOLDERS
# ==========================

os.makedirs("dncnn_dataset/clean", exist_ok=True)
os.makedirs("dncnn_dataset/attacked", exist_ok=True)
os.makedirs("dncnn_dataset/noise", exist_ok=True)

# ==========================
# DATASET
# ==========================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dataset = datasets.ImageFolder(
    root="dataset_split/train",
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=1,
    shuffle=False
)

# ==========================
# MODEL
# ==========================

model = models.resnet50(weights=None)

num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

model.load_state_dict(
    torch.load(
        "models/resnet50_kidney.pth",
        map_location=device
    )
)

model = model.to(device)
model.eval()

criterion = nn.CrossEntropyLoss()

# ==========================
# GENERATE DATASET
# ==========================

print("\nGenerating DnCNN Dataset...")

count = 0

for image, label in train_loader:

    image = image.to(device)
    label = label.to(device)

    image.requires_grad = True

    output = model(image)

    loss = criterion(output, label)

    model.zero_grad()

    loss.backward()

    grad = image.grad.data

    attacked = image + EPSILON * grad.sign()

    noise = attacked - image

    filename = f"image_{count:06d}.pt"

    torch.save(
        image.cpu(),
        os.path.join(
            "dncnn_dataset/clean",
            filename
        )
    )

    torch.save(
        attacked.cpu(),
        os.path.join(
            "dncnn_dataset/attacked",
            filename
        )
    )

    torch.save(
        noise.cpu(),
        os.path.join(
            "dncnn_dataset/noise",
            filename
        )
    )

    count += 1

    if count % 500 == 0:
        print(f"Processed {count} images")

print("\nDone!")
print(f"Total Images Saved: {count}")
print("Saved folders:")
print("dncnn_dataset/clean")
print("dncnn_dataset/attacked")
print("dncnn_dataset/noise")
