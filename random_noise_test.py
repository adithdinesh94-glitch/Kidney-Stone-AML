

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
# EPSILONS
# ==========================

epsilons = [0.00, 0.10, 0.20, 0.30, 0.40, 0.50]

# ==========================
# TEST DATA
# ==========================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_dataset = datasets.ImageFolder(
    root="dataset_split/test",
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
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

# ==========================
# RANDOM NOISE TEST
# ==========================

print("\nRANDOM NOISE RESULTS")
print("-" * 40)

for epsilon in epsilons:

    correct = 0
    total = 0

    for image, label in test_loader:

        image = image.to(device)
        label = label.to(device)

        # Random sign noise
        noise = torch.randn_like(image)

        attacked = image + epsilon * noise.sign()

        output = model(attacked)

        _, pred = torch.max(output, 1)

        total += 1

        if pred.item() == label.item():
            correct += 1

    accuracy = 100 * correct / total

    print(
        f"Epsilon = {epsilon:.2f} | Accuracy = {accuracy:.2f}%"
    )