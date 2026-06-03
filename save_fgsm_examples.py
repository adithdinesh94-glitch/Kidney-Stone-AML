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
# CREATE OUTPUT FOLDER
# ==========================

os.makedirs(
    "results/fgsm_examples",
    exist_ok=True
)

# ==========================
# TRANSFORM
# ==========================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==========================
# DATASET
# ==========================

dataset = datasets.ImageFolder(
    root="dataset_split/test",
    transform=transform
)

# Load only one image
image, label = dataset[0]

image = image.unsqueeze(0).to(device)

# ==========================
# MODEL
# ==========================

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

criterion = nn.CrossEntropyLoss()

# ==========================
# DENORMALIZATION
# ==========================

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(3, 1, 1)


def denormalize(img):
    img = img.cpu()
    img = img.squeeze(0)
    img = img * std + mean
    return torch.clamp(img, 0, 1)


# ==========================
# SAVE ORIGINAL IMAGE
# ==========================

save_image(
    denormalize(image),
    "results/fgsm_examples/original.png"
)

print("Saved: original.png")

# ==========================
# FGSM ATTACK
# ==========================

epsilons = [
    0.03,
    0.30,
    0.50
]

for epsilon in epsilons:

    img = image.clone().detach()

    img.requires_grad = True

    output = model(img)

    pred_before = output.argmax(1).item()

    target = torch.tensor(
        [label],
        device=device
    )

    loss = criterion(
        output,
        target
    )

    model.zero_grad()

    loss.backward()

    data_grad = img.grad.data

    attacked = img + epsilon * data_grad.sign()

    output_adv = model(attacked)

    pred_after = output_adv.argmax(1).item()

    # Save attacked image

    save_image(
        denormalize(attacked),
        f"results/fgsm_examples/fgsm_{epsilon}.png"
    )

    # Save difference image (enhanced visualization)

    difference = attacked - img

    difference = difference.squeeze(0)

    # Convert perturbation to absolute magnitude
    difference = torch.abs(difference)

    # Amplify perturbation visibility
    difference = difference * 10

    # Keep values in valid image range
    difference = torch.clamp(
        difference,
        0,
        1
    )

    save_image(
        difference.cpu(),
        f"results/fgsm_examples/diff_{epsilon}.png"
    )

    print(
        f"Epsilon={epsilon} | "
        f"Before={pred_before} | "
        f"After={pred_after}"
    )

print("\nDone!")
print("Check:")
print("results/fgsm_examples/")