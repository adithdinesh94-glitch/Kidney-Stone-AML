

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
# DNCNN MODEL
# ==========================

class DnCNN(nn.Module):

    def __init__(self, depth=17, channels=32, image_channels=3):
        super().__init__()

        layers = []

        layers.append(nn.Conv2d(image_channels, channels, 3, padding=1))
        layers.append(nn.ReLU(inplace=True))

        for _ in range(depth - 2):
            layers.append(nn.Conv2d(channels, channels, 3, padding=1))
            layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(channels, image_channels, 3, padding=1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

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

print("Test Images:", len(test_dataset))

# ==========================
# RESNET50
# ==========================

resnet = models.resnet50(weights=None)
resnet.fc = nn.Linear(resnet.fc.in_features, 2)

resnet.load_state_dict(
    torch.load(
        "models/resnet50_kidney.pth",
        map_location=device
    )
)

resnet = resnet.to(device)
resnet.eval()

# ==========================
# DNCNN
# ==========================

dncnn = DnCNN().to(device)

dncnn.load_state_dict(
    torch.load(
        "models/dncnn.pth",
        map_location=device
    )
)

dncnn.eval()

criterion = nn.CrossEntropyLoss()

# ==========================
# EVALUATION
# ==========================

correct = 0
total = 0

print("\nEvaluating FGSM + DnCNN + ResNet50")
print("-" * 50)

for image, label in test_loader:

    image = image.to(device)
    label = label.to(device)

    image.requires_grad = True

    output = resnet(image)

    loss = criterion(output, label)

    resnet.zero_grad()

    loss.backward()

    attacked = image + EPSILON * image.grad.sign()

    with torch.no_grad():

        predicted_noise = dncnn(attacked)

        recovered = attacked - predicted_noise

        output = resnet(recovered)

        _, pred = torch.max(output, 1)

    total += 1

    if pred.item() == label.item():
        correct += 1

accuracy = 100 * correct / total

print(f"FGSM Epsilon = {EPSILON}")
print(f"Recovered Accuracy = {accuracy:.2f}%")