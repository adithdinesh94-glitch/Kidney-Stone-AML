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
# PARAMETERS
# ==========================

EPSILONS = [0.01, 0.03, 0.05, 0.10, 0.20, 0.30]
STEPS = 40
MOMENTUM = 1.0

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
# LOAD MODELS
# ==========================

# ResNet50 (classifier)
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

# DnCNN (denoiser)
dncnn = DnCNN().to(device)

dncnn.load_state_dict(
    torch.load(
        "models/dncnn.pth",
        map_location=device
    )
)

dncnn.eval()

criterion = nn.CrossEntropyLoss()

# Normalization statistics
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

# Valid range after normalization
NORM_MIN = (0 - MEAN) / STD
NORM_MAX = (1 - MEAN) / STD

# ==========================
# MIM ATTACK FUNCTION
# ==========================

def mim_attack(model, images, labels, epsilon, steps, momentum):
    """
    Momentum Iterative Method (MIM) Attack
    """
    alpha = epsilon / steps
    
    original_images = images.clone().detach()
    perturbed_images = images.clone().detach()
    
    # Initialize momentum accumulator
    momentum_buffer = torch.zeros_like(images)
    
    for _ in range(steps):
        
        perturbed_images.requires_grad = True
        
        outputs = model(perturbed_images)
        loss = criterion(outputs, labels)
        
        model.zero_grad()
        loss.backward()
        
        # Get gradient
        grad = perturbed_images.grad.data
        
        # Normalize gradient
        grad_normalized = grad / (torch.abs(grad).mean() + 1e-10)
        
        # Update momentum buffer
        momentum_buffer = momentum * momentum_buffer + grad_normalized
        
        # Apply momentum-based perturbation
        adv_images = perturbed_images + alpha * momentum_buffer.sign()
        
        # Clip to epsilon ball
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

print("\n" + "=" * 60)
print(f"Testing Epsilons: {EPSILONS}")
print(f"Steps: {STEPS}, Momentum: {MOMENTUM}")
print("=" * 60)

overall_start_time = time.time()
num_epsilons = len(EPSILONS)

for eps_idx, EPSILON in enumerate(EPSILONS, start=1):

    correct_attacked = 0  # Accuracy on MIM attacks (without defense)
    correct_recovered = 0  # Accuracy with DnCNN defense
    total = 0
    
    start_time = time.time()

    print(
        f"\nEvaluating MIM + DnCNN {eps_idx}/{num_epsilons} "
        f"| Epsilon = {EPSILON}"
    )
    print("-" * 60)

    for idx, (image, label) in enumerate(test_loader):

        image = image.to(device)
        label = label.to(device)

        # Generate MIM attack
        attacked_image = mim_attack(
            resnet,
            image,
            label,
            EPSILON,
            STEPS,
            MOMENTUM
        )

        # Test 1: Accuracy on attacked images (no defense)
        with torch.no_grad():
            output = resnet(attacked_image)
            _, pred = torch.max(output, 1)

        if pred.item() == label.item():
            correct_attacked += 1

        # Test 2: Accuracy with DnCNN defense
        with torch.no_grad():
            predicted_noise = dncnn(attacked_image)
            recovered = attacked_image - predicted_noise
            output = resnet(recovered)
            _, pred = torch.max(output, 1)

        if pred.item() == label.item():
            correct_recovered += 1

        total += 1

        if (idx + 1) % 50 == 0:
            elapsed = time.time() - start_time
            avg_time_per_image = elapsed / (idx + 1)
            remaining_images = len(test_dataset) - (idx + 1)
            eta_current = avg_time_per_image * remaining_images
            progress = 100 * (idx + 1) / len(test_dataset)

            print(
                f"Processed {idx+1}/{len(test_dataset)} "
                f"({progress:.1f}%) | "
                f"ETA: {eta_current/60:.1f} min"
            )

    accuracy_attacked = 100 * correct_attacked / total
    accuracy_recovered = 100 * correct_recovered / total
    improvement = accuracy_recovered - accuracy_attacked
    total_time = time.time() - start_time

    print(f"\nEpsilon = {EPSILON:.2f}")
    print(f"  ❌ Without Defense: {accuracy_attacked:.2f}%")
    print(f"  ✅ With DnCNN:     {accuracy_recovered:.2f}%")
    print(f"  📈 Improvement:    +{improvement:.2f}%")
    print(f"  ⏱️  Time:           {total_time/60:.2f} minutes")

print("\n" + "=" * 60)
print("ALL EPSILON TESTS COMPLETED")
print(
    f"Total Experiment Time = "
    f"{(time.time()-overall_start_time)/60:.2f} min"
)
