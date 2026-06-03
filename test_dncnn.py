

import os
import torch
import torch.nn as nn

from torchvision import datasets, transforms, models
from torchvision.utils import save_image

# ==========================
# DEVICE
# ==========================

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)

# ==========================
# OUTPUT FOLDER
# ==========================

os.makedirs(
    "results/dncnn_examples",
    exist_ok=True
)

# ==========================
# DNCNN MODEL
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
# LOAD DNCNN
# ==========================

dncnn = DnCNN().to(device)

dncnn.load_state_dict(
    torch.load(
        "models/dncnn.pth",
        map_location=device
    )
)

dncnn.eval()

# ==========================
# TEST IMAGE
# ==========================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder(
    root="dataset_split/test",
    transform=transform
)

image, label = dataset[0]

image = image.unsqueeze(0).to(device)

# ==========================
# FGSM ATTACK
# ==========================

EPSILON = 0.30

criterion = nn.CrossEntropyLoss()

image.requires_grad = True

output = resnet(image)

loss = criterion(
    output,
    torch.tensor([label], device=device)
)

resnet.zero_grad()

loss.backward()

attacked = image + EPSILON * image.grad.sign()

# ==========================
# DNCNN RECOVERY
# ==========================

with torch.no_grad():

    predicted_noise = dncnn(attacked)

    recovered = attacked - predicted_noise

# ==========================
# DENORMALIZE
# ==========================

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(3, 1, 1)


def denormalize(img):
    img = img.detach().cpu().squeeze(0)
    img = img * std + mean
    return torch.clamp(img, 0, 1)

# ==========================
# SAVE IMAGES
# ==========================

save_image(
    denormalize(image),
    "results/dncnn_examples/original.png"
)

save_image(
    denormalize(attacked),
    "results/dncnn_examples/attacked.png"
)

noise_vis = predicted_noise.abs()
noise_vis = noise_vis / (noise_vis.max() + 1e-8)

save_image(
    noise_vis.cpu().squeeze(0),
    "results/dncnn_examples/predicted_noise.png"
)

save_image(
    denormalize(recovered),
    "results/dncnn_examples/recovered.png"
)

print("Saved:")
print("original.png")
print("attacked.png")
print("predicted_noise.png")
print("recovered.png")
print("\nCheck: results/dncnn_examples/")