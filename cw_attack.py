import torch
import torch.nn as nn
import torch.optim as optim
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

# CW iterations (500 is standard for CW attacks)
CW_STEPS = 500

# All epsilon values (same as PGD for fair comparison)
ALL_EPSILONS = [0.01, 0.03, 0.05, 0.10, 0.20, 0.30]

# Map epsilon to confidence parameter (c)
# Higher epsilon -> higher c (allows larger perturbations)
EPSILON_TO_C = {
    0.01: 0.1,
    0.03: 0.3,
    0.05: 0.5,
    0.10: 1.0,
    0.20: 2.0,
    0.30: 5.0
}

# ========================================
# BATCH SELECTION: Choose which batch to run
# ========================================
# Batch 1: Weak attacks
BATCH = 1
# Batch 2: Medium attacks
# BATCH = 2
# Batch 3: Strong attacks
# BATCH = 3

if BATCH == 1:
    EPSILONS = [0.01, 0.03, 0.05]
    print("\n🔹 Running BATCH 1: Weak Attacks")
elif BATCH == 2:
    EPSILONS = [0.10, 0.20]
    print("\n🔹 Running BATCH 2: Medium Attacks")
elif BATCH == 3:
    EPSILONS = [0.30]
    print("\n🔹 Running BATCH 3: Strong Attacks")
else:
    raise ValueError(f"Invalid BATCH number: {BATCH}. Choose 1, 2, or 3.")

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
# CW L2 ATTACK
# ==========================

def cw_attack(model, images, labels, epsilon, c_value, steps=500, kappa=0.0):
    """
    Carlini-Wagner L2 Attack
    
    Uses tanh transformation to handle box constraints:
    x' = tanh(w) / 2 + 0.5  (maps [-inf, inf] to [0, 1])
    
    Loss function:
    L = CrossEntropy(model(x'), target) + c * max(0, f(x') - target + kappa)
    where f(x') is the model's confidence for true class
    
    Args:
        model: Target model
        images: Original images (normalized to [-inf, inf] via tanh inverse)
        labels: True labels
        epsilon: L2 perturbation budget (in normalized space)
        c_value: Confidence parameter (controls perturbation size)
        steps: Number of optimization iterations (500 standard for CW)
        kappa: Confidence margin (higher = more aggressive)
    
    Returns:
        Perturbed images in normalized space
    """
    
    # Denormalize images to [0, 1] for tanh transformation
    images_denorm = images * STD + MEAN
    images_denorm = torch.clamp(images_denorm, 0, 1)
    
    # Initialize w via tanh inverse: w = arctanh(2*x - 1)
    # Use approximation: arctanh(y) ≈ 0.5 * ln((1+y)/(1-y))
    w = torch.zeros_like(images_denorm)
    for i in range(images_denorm.size(1)):
        channel_data = images_denorm[:, i:i+1, :, :]
        channel_data = torch.clamp(channel_data * 2 - 1, -0.999, 0.999)
        w[:, i:i+1, :, :] = 0.5 * torch.log((1 + channel_data) / (1 - channel_data))
    
    w.requires_grad = True
    
    # Adam optimizer for w (not the image directly)
    optimizer = optim.Adam([w], lr=0.01)
    
    best_perturbed = None
    best_loss = float('inf')
    
    for iteration in range(steps):
        
        optimizer.zero_grad()
        
        # Map w back to image space via tanh
        x_perturbed_denorm = torch.tanh(w) / 2 + 0.5
        x_perturbed_denorm = torch.clamp(x_perturbed_denorm, 0, 1)
        
        # Normalize back to training distribution
        x_perturbed = (x_perturbed_denorm - MEAN) / STD
        x_perturbed = torch.clamp(x_perturbed, NORM_MIN, NORM_MAX)
        
        # Model forward pass
        outputs = model(x_perturbed)
        
        # CW Loss: CE loss + perturbation penalty
        ce_loss = criterion(outputs, labels)
        
        # L2 perturbation in normalized space
        delta_norm = x_perturbed - images
        l2_loss = torch.sum(delta_norm ** 2)
        
        # Combined loss (c scales the L2 perturbation)
        total_loss = ce_loss + c_value * l2_loss / (224 * 224 * 3)  # Normalize by image size
        
        total_loss.backward()
        optimizer.step()
        
        # Track best perturbation
        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_perturbed = x_perturbed.detach().clone()
    
    # If no successful perturbation found, return original
    if best_perturbed is None:
        return images.clone()
    
    # Enforce epsilon constraint on L2 norm
    delta = best_perturbed - images
    norm = torch.norm(delta)
    if norm > epsilon:
        delta = delta / norm * epsilon
    
    final_perturbed = torch.clamp(
        images + delta,
        NORM_MIN,
        NORM_MAX
    )
    
    return final_perturbed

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

print(f"\n✅ Clean Accuracy = {clean_accuracy:.2f}%")
print("\n" + "=" * 70)
print(f"Testing Epsilons (L2): {EPSILONS}")
print(f"CW Steps: {CW_STEPS}, Optimizer: Adam, Learning Rate: 0.01")
print("=" * 70)

overall_start_time = time.time()
num_epsilons = len(EPSILONS)

for eps_idx, EPSILON in enumerate(EPSILONS, start=1):

    correct = 0
    start_time = time.time()
    
    # Get confidence parameter for this epsilon
    c_value = EPSILON_TO_C[EPSILON]

    print(
        f"\nRunning CW L2 Attack {eps_idx}/{num_epsilons} "
        f"| Epsilon = {EPSILON} | c = {c_value}"
    )
    print("-" * 70)

    for idx, (images, labels) in enumerate(test_loader):

        images = images.to(device)
        labels = labels.to(device)

        attacked_images = cw_attack(
            model,
            images,
            labels,
            epsilon=EPSILON,
            c_value=c_value,
            steps=CW_STEPS
        )

        with torch.no_grad():
            outputs = model(attacked_images)
            _, predicted = torch.max(outputs, 1)

        if predicted.item() == labels.item():
            correct += 1

        # Progress indicator
        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(test_dataset)} images")

    elapsed_time = time.time() - start_time
    accuracy = 100 * correct / len(test_dataset)
    
    print(f"  Time: {elapsed_time:.2f}s | Accuracy: {accuracy:.2f}%")

overall_elapsed_time = time.time() - overall_start_time

print("\n" + "=" * 70)
print("📊 CW L2 ATTACK RESULTS")
print("=" * 70)
print(f"Clean Accuracy:        {clean_accuracy:.2f}%")
print(f"Total Evaluation Time: {overall_elapsed_time:.2f}s")
print("=" * 70)
