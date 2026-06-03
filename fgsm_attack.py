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
# EPSILON VALUES
# ==========================

epsilons = [
    0.00,
    0.01,
    0.03,
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50
]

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

criterion = nn.CrossEntropyLoss()

# ==========================
# FGSM ATTACK FUNCTION
# ==========================

def fgsm_attack(image, epsilon, data_grad):

    sign_grad = data_grad.sign()

    perturbed_image = image + epsilon * sign_grad

    return perturbed_image

# ==========================
# MULTIPLE EPSILON TEST
# ==========================

print("\nFGSM RESULTS")
print("-" * 40)

for EPSILON in epsilons:

    correct = 0
    total = 0

    for image, label in test_loader:

        image = image.to(device)
        label = label.to(device)

        image.requires_grad = True

        output = model(image)

        loss = criterion(output, label)

        model.zero_grad()

        loss.backward()

        data_grad = image.grad.data

        attacked_image = fgsm_attack(
            image,
            EPSILON,
            data_grad
        )

        output = model(attacked_image)

        _, pred = torch.max(output, 1)

        total += 1

        if pred.item() == label.item():
            correct += 1

    accuracy = 100 * correct / total

    print(
        f"Epsilon = {EPSILON:.2f} | Accuracy = {accuracy:.2f}%"
    )