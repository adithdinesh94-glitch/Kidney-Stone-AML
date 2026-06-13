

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
# PARAMETERS
# ==========================

EPSILON = 0.30

# ==========================
# TEST DATASET
# ==========================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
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
# LOAD RESNET50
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

resnet = resnet.to(device)
resnet.eval()

# Feature extractor
feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
feature_extractor = feature_extractor.to(device)
feature_extractor.eval()

# ==========================
# LOAD DNCNN
# ==========================

class DnCNN(nn.Module):

    def __init__(self, depth=17, channels=32, image_channels=3):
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


dncnn = DnCNN().to(device)

dncnn.load_state_dict(
    torch.load(
        "models/dncnn.pth",
        map_location=device,
        weights_only=False
    )
)

dncnn.eval()

# ==========================
# LOAD CFML CENTROIDS
# ==========================

normal_centroid = torch.load(
    "models/normal_centroid.pt",
    map_location=device,
    weights_only=False
).to(device)

stone_centroid = torch.load(
    "models/stone_centroid.pt",
    map_location=device,
    weights_only=False
).to(device)

# ==========================
# FGSM ATTACK
# ==========================

criterion = nn.CrossEntropyLoss()


def fgsm_attack(image, epsilon, data_grad):
    return image + epsilon * data_grad.sign()

# ==========================
# EVALUATION
# ==========================

correct = 0
total = 0

print("\nEvaluating FGSM + DnCNN + CFML")
print("-" * 50)

for image, label in test_loader:

    image = image.to(device)
    label = label.to(device)

    image.requires_grad = True

    output = resnet(image)

    loss = criterion(output, label)

    resnet.zero_grad()

    loss.backward()

    attacked = fgsm_attack(
        image,
        EPSILON,
        image.grad.data
    )

    with torch.no_grad():

        predicted_noise = dncnn(attacked)

        recovered = attacked - predicted_noise

        feature = feature_extractor(recovered)
        feature = feature.view(feature.size(0), -1)

        d_normal = torch.norm(
            feature - normal_centroid,
            dim=1
        )

        d_stone = torch.norm(
            feature - stone_centroid,
            dim=1
        )

        pred = torch.where(
            d_normal < d_stone,
            torch.tensor(0, device=device),
            torch.tensor(1, device=device)
        )

    total += 1

    if pred.item() == label.item():
        correct += 1

accuracy = 100 * correct / total

print(f"FGSM Epsilon = {EPSILON}")
print(f"CFML Accuracy = {accuracy:.2f}%")