import torch
import torch.nn as nn

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# =====================================
# DEVICE
# =====================================

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)

# =====================================
# TEST TRANSFORMS
# =====================================

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================
# LOAD TEST DATASET
# =====================================

test_dataset = datasets.ImageFolder(
    root="dataset_split/test",
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

print("Classes:", test_dataset.classes)
print("Test Images:", len(test_dataset))

# =====================================
# LOAD MODEL
# =====================================

model = models.resnet50(weights=None)

num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    2
)

model.load_state_dict(
    torch.load(
        "models/resnet50_kidney.pth",
        map_location=device
    )
)

model = model.to(device)
model.eval()

print("Model loaded successfully!")

# =====================================
# TESTING
# =====================================

all_labels = []
all_predictions = []

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())

# =====================================
# RESULTS
# =====================================

accuracy = 100 * correct / total

print("\n" + "=" * 50)
print(f"TEST ACCURACY: {accuracy:.2f}%")
print("=" * 50)

print("\nClassification Report:")
print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=test_dataset.classes
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        all_labels,
        all_predictions
    )
)