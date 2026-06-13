import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import time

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

# Batch 1 (weak attacks)
EPSILONS = [0.02, 0.05]
ALPHA = 0.01
STEPS = 40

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
print("Class Mapping:", test_dataset.class_to_idx)

# ==========================
# LOAD MODEL
# ==========================

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(
    torch.load(
        "models/resnet50_kidney.pth",
        map_location=device,
        weights_only=False
    )
)

model = model.to(device)
model.eval()

criterion = nn.CrossEntropyLoss()

# Normalization statistics used during training
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

# Valid range after normalization
NORM_MIN = (0 - MEAN) / STD
NORM_MAX = (1 - MEAN) / STD

# ==========================
# PGD ATTACK
# ==========================


def pgd_attack(model, images, labels, epsilon, alpha, steps):

    original_images = images.clone().detach()

    perturbed_images = images.clone().detach()

    for _ in range(steps):

        perturbed_images.requires_grad = True

        outputs = model(perturbed_images)

        loss = criterion(outputs, labels)

        model.zero_grad()
        loss.backward()

        adv_images = perturbed_images + alpha * perturbed_images.grad.sign()

        eta = torch.clamp(
            adv_images - original_images,
            min=-epsilon,
            max=epsilon
        )

        perturbed_images = torch.max(
            torch.min(original_images + eta, NORM_MAX),
            NORM_MIN
        ).detach()

    return perturbed_images

# ==========================
# EVALUATION
# ==========================

# Clean accuracy (measured once)
clean_correct = 0

for images, labels in test_loader:
    images = images.to(device)
    labels = labels.to(device)

    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

    if predicted.item() == labels.item():
        clean_correct += 1

clean_accuracy = 100 * clean_correct / len(test_dataset)

print(f"\nClean Accuracy = {clean_accuracy:.2f}%")
print("=" * 60)

overall_start_time = time.time()
num_epsilons = len(EPSILONS)

for eps_idx, EPSILON in enumerate(EPSILONS, start=1):

    correct = 0
    start_time = time.time()

    print(
        f"\nRunning PGD Attack {eps_idx}/{num_epsilons} "
        f"| Epsilon = {EPSILON}"
    )
    print("-" * 60)

    for idx, (images, labels) in enumerate(test_loader):

        images = images.to(device)
        labels = labels.to(device)

        attacked_images = pgd_attack(
            model,
            images,
            labels,
            EPSILON,
            ALPHA,
            STEPS
        )

        with torch.no_grad():
            outputs = model(attacked_images)
            _, predicted = torch.max(outputs, 1)

        if predicted.item() == labels.item():
            correct += 1

        if (idx + 1) % 50 == 0:

            elapsed = time.time() - start_time

            avg_time_per_image = elapsed / (idx + 1)

            remaining_images = len(test_dataset) - (idx + 1)

            eta_current = avg_time_per_image * remaining_images

            progress = 100 * (idx + 1) / len(test_dataset)

            overall_elapsed = time.time() - overall_start_time

            completed_eps = (
                eps_idx - 1
                + (idx + 1) / len(test_dataset)
            )

            avg_time_per_eps = overall_elapsed / completed_eps

            remaining_eps = num_epsilons - completed_eps

            eta_overall = avg_time_per_eps * remaining_eps

            print(
                f"Processed {idx+1}/{len(test_dataset)} "
                f"({progress:.1f}%) | "
                f"ETA Current: {eta_current/60:.1f} min | "
                f"ETA Overall: {eta_overall/60:.1f} min"
            )

    accuracy = 100 * correct / len(test_dataset)
    total_time = time.time() - start_time

    print(f"PGD Accuracy = {accuracy:.2f}%")
    print(f"Time = {total_time/60:.2f} minutes")

    overall_elapsed = time.time() - overall_start_time

    print(
        f"Completed {eps_idx}/{num_epsilons} epsilons | "
        f"Total Elapsed = {overall_elapsed/60:.2f} min"
    )

print("\n" + "=" * 60)
print("ALL EPSILON TESTS COMPLETED")
print(
    f"Total Experiment Time = "
    f"{(time.time()-overall_start_time)/60:.2f} min"
)