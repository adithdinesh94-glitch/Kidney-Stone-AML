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

CW_STEPS = 500

# All epsilon values
ALL_EPSILONS = [0.01, 0.03, 0.05, 0.10, 0.20, 0.30]

# Map epsilon to confidence parameter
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
# LOAD MODELS
# ==========================

# ResNet50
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

# DnCNN
dncnn = DnCNN().to(device)
dncnn.load_state_dict(
    torch.load(
        "models/dncnn.pth",
        map_location=device,
        weights_only=False
    )
)
dncnn.eval()

# Normalization statistics
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

NORM_MIN = (0 - MEAN) / STD
NORM_MAX = (1 - MEAN) / STD

# ==========================
# CW L2 ATTACK
# ==========================

def cw_attack(model, images, labels, epsilon, c_value, steps=500):
    """
    Carlini-Wagner L2 Attack (see cw_attack.py for detailed docs)
    """
    
    # Denormalize to [0, 1]
    images_denorm = images * STD + MEAN
    images_denorm = torch.clamp(images_denorm, 0, 1)
    
    # Initialize w via tanh inverse
    w = torch.zeros_like(images_denorm)
    for i in range(images_denorm.size(1)):
        channel_data = images_denorm[:, i:i+1, :, :]
        channel_data = torch.clamp(channel_data * 2 - 1, -0.999, 0.999)
        w[:, i:i+1, :, :] = 0.5 * torch.log((1 + channel_data) / (1 - channel_data))
    
    w.requires_grad = True
    optimizer = optim.Adam([w], lr=0.01)
    
    best_perturbed = None
    best_loss = float('inf')
    
    for iteration in range(steps):
        optimizer.zero_grad()
        
        # Map w back via tanh
        x_perturbed_denorm = torch.tanh(w) / 2 + 0.5
        x_perturbed_denorm = torch.clamp(x_perturbed_denorm, 0, 1)
        
        # Normalize
        x_perturbed = (x_perturbed_denorm - MEAN) / STD
        x_perturbed = torch.clamp(x_perturbed, NORM_MIN, NORM_MAX)
        
        # Forward pass
        outputs = model(x_perturbed)
        ce_loss = criterion(outputs, labels)
        
        # L2 perturbation
        delta_norm = x_perturbed - images
        l2_loss = torch.sum(delta_norm ** 2)
        
        total_loss = ce_loss + c_value * l2_loss / (224 * 224 * 3)
        
        total_loss.backward()
        optimizer.step()
        
        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_perturbed = x_perturbed.detach().clone()
    
    if best_perturbed is None:
        return images.clone()
    
    # Enforce epsilon constraint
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
# EVALUATION: CW Attack vs DnCNN Defense
# ==========================

print("\n" + "=" * 70)
print("CW L2 Attack + DnCNN Defense Generalization")
print("=" * 70)

overall_start_time = time.time()

results = []

for eps_idx, EPSILON in enumerate(EPSILONS, start=1):
    
    c_value = EPSILON_TO_C[EPSILON]
    
    without_defense_correct = 0
    with_defense_correct = 0
    
    start_time = time.time()
    
    print(
        f"\nEpsilon = {EPSILON} | c = {c_value} "
        f"({eps_idx}/{len(EPSILONS)})"
    )
    print("-" * 70)
    
    for idx, (images, labels) in enumerate(test_loader):
        
        images = images.to(device)
        labels = labels.to(device)
        
        # Generate CW attack
        attacked_images = cw_attack(
            model,
            images,
            labels,
            epsilon=EPSILON,
            c_value=c_value,
            steps=CW_STEPS
        )
        
        # Without defense: direct classification
        with torch.no_grad():
            outputs_without = model(attacked_images)
            _, pred_without = torch.max(outputs_without, 1)
        
        if pred_without.item() == labels.item():
            without_defense_correct += 1
        
        # With DnCNN defense: denoise then classify
        with torch.no_grad():
            noise_pred = dncnn(attacked_images)
            denoised_images = attacked_images - noise_pred
            
            # Clamp to valid range
            denoised_images = torch.clamp(denoised_images, NORM_MIN, NORM_MAX)
            
            outputs_with = model(denoised_images)
            _, pred_with = torch.max(outputs_with, 1)
        
        if pred_with.item() == labels.item():
            with_defense_correct += 1
        
        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(test_dataset)} images")
    
    without_defense_acc = 100 * without_defense_correct / len(test_dataset)
    with_defense_acc = 100 * with_defense_correct / len(test_dataset)
    improvement = with_defense_acc - without_defense_acc
    
    elapsed = time.time() - start_time
    
    print(
        f"  Without Defense: {without_defense_acc:.2f}% | "
        f"With Defense: {with_defense_acc:.2f}% | "
        f"Improvement: +{improvement:.2f}%"
    )
    print(f"  Time: {elapsed:.2f}s")
    
    results.append({
        'epsilon': EPSILON,
        'without_defense': without_defense_acc,
        'with_defense': with_defense_acc,
        'improvement': improvement
    })

overall_elapsed = time.time() - overall_start_time

# Print summary
print("\n" + "=" * 70)
print("📊 SUMMARY: CW + DnCNN Defense Generalization")
print("=" * 70)

for r in results:
    print(
        f"ε={r['epsilon']:5.2f} | "
        f"Attacked: {r['without_defense']:6.2f}% | "
        f"Recovered: {r['with_defense']:6.2f}% | "
        f"Gain: {r['improvement']:+6.2f}%"
    )

print(f"\nTotal Time: {overall_elapsed:.2f}s")
print("=" * 70)
