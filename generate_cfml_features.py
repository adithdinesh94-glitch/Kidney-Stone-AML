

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
# DATASET
# ==========================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder(
    "dataset_split/train",
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=False
)

print("Training Images:", len(train_dataset))
print("Classes:", train_dataset.classes)

# ==========================
# RESNET50 FEATURE EXTRACTOR
# ==========================

resnet = models.resnet50(weights=None)
resnet.fc = nn.Linear(resnet.fc.in_features, 2)

resnet.load_state_dict(
    torch.load(
        "models/resnet50_kidney.pth",
        map_location=device,
        weights_only=False
    )
)

feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
feature_extractor = feature_extractor.to(device)
feature_extractor.eval()

# ==========================
# FEATURE COLLECTION
# ==========================

normal_features = []
stone_features = []

print("\nExtracting Features...")

with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(device)

        features = feature_extractor(images)
        features = features.view(features.size(0), -1)

        for feature, label in zip(features, labels):

            if label.item() == 0:
                normal_features.append(feature.cpu())
            else:
                stone_features.append(feature.cpu())

        if (batch_idx + 1) % 20 == 0:
            print(f"Processed {batch_idx + 1}/{len(train_loader)} batches")

# ==========================
# COMPUTE CENTROIDS
# ==========================

normal_features = torch.stack(normal_features)
stone_features = torch.stack(stone_features)

normal_centroid = normal_features.mean(dim=0)
stone_centroid = stone_features.mean(dim=0)

print("\nFeature Dimension:", normal_centroid.shape[0])
print("Normal Samples:", len(normal_features))
print("Stone Samples:", len(stone_features))

# ==========================
# SAVE CENTROIDS
# ==========================

os.makedirs("models", exist_ok=True)

torch.save(
    normal_centroid,
    "models/normal_centroid.pt"
)

torch.save(
    stone_centroid,
    "models/stone_centroid.pt"
)

print("\nCFML Centroids Saved")
print("models/normal_centroid.pt")
print("models/stone_centroid.pt")