import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# =====================================
# DEVICE
# =====================================

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)

# =====================================
# IMAGE TRANSFORMS
# =====================================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================
# LOAD DATASET
# =====================================

train_dataset = datasets.ImageFolder(
    root="dataset_split/train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    root="dataset_split/val",
    transform=val_transform
)

print("\nClasses:", train_dataset.classes)
print("Train Images:", len(train_dataset))
print("Validation Images:", len(val_dataset))

# =====================================
# DATALOADERS
# =====================================

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

# =====================================
# LOAD RESNET50
# =====================================

print("\nLoading ResNet50...")

model = models.resnet50(
    weights=models.ResNet50_Weights.IMAGENET1K_V2
)

# Replace final layer

num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    2
)

model = model.to(device)

# =====================================
# LOSS & OPTIMIZER
# =====================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001
)

# =====================================
# TRAINING
# =====================================

EPOCHS = 10

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    # ==========================
    # VALIDATION
    # ==========================

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {avg_loss:.4f} "
        f"Val Accuracy: {accuracy:.2f}%"
    )

# =====================================
# SAVE MODEL
# =====================================

torch.save(
    model.state_dict(),
    "models/resnet50_kidney.pth"
)

print("\nModel saved successfully!")