"""
Generate adversarial attack datasets for EWC continual learning.

Creates PyTorch datasets:
- Task 1 (FGSM): Already exists in models/dncnn.pth training
- Task 2 (PGD): Generate attacked images + noise targets
- Task 3 (MIM): Generate attacked images + noise targets
- Task 4 (CW): Generate attacked images + noise targets

All stored as .pt files for efficient DataLoader integration.
"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, TensorDataset
import os

# ==========================
# DEVICE
# ==========================

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)

# ==========================
# LOAD RESNET50 MODEL (for verification)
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

# ==========================
# NORMALIZATION
# ==========================

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
NORM_MIN = (0 - MEAN) / STD
NORM_MAX = (1 - MEAN) / STD

# ==========================
# ATTACK PARAMETERS
# ==========================

EPSILON = 0.2  # Fixed epsilon for consistency
PGD_STEPS = 40
MIM_STEPS = 40
CW_STEPS = 500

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
    batch_size=32,  # Batch for efficiency
    shuffle=False
)

print(f"Test dataset size: {len(test_dataset)} images")

# ==========================
# ATTACK FUNCTIONS
# ==========================

def pgd_attack(model, images, labels, epsilon, steps):
    """PGD Attack"""
    alpha = epsilon / steps
    original_images = images.clone().detach()
    perturbed_images = images.clone().detach()
    
    for _ in range(steps):
        perturbed_images.requires_grad = True
        outputs = model(perturbed_images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        
        model.zero_grad()
        loss.backward()
        
        adv_images = perturbed_images + alpha * perturbed_images.grad.sign()
        
        eta = torch.clamp(
            adv_images - original_images,
            min=-epsilon,
            max=epsilon
        )
        
        perturbed_images = torch.clamp(
            original_images + eta,
            NORM_MIN,
            NORM_MAX
        ).detach()
    
    return perturbed_images


def mim_attack(model, images, labels, epsilon, steps, mu=1.0):
    """Momentum Iterative Method Attack"""
    alpha = epsilon / steps
    original_images = images.clone().detach()
    perturbed_images = images.clone().detach()
    momentum_buffer = torch.zeros_like(images)
    
    for _ in range(steps):
        perturbed_images.requires_grad = True
        outputs = model(perturbed_images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        
        model.zero_grad()
        loss.backward()
        
        grad = perturbed_images.grad
        grad_norm = torch.norm(grad, p=2, keepdim=True, dim=[1, 2, 3])
        grad_normalized = grad / (grad_norm + 1e-8)
        
        momentum_buffer = mu * momentum_buffer + grad_normalized
        
        adv_images = perturbed_images + alpha * momentum_buffer.sign()
        
        eta = torch.clamp(
            adv_images - original_images,
            min=-epsilon,
            max=epsilon
        )
        
        perturbed_images = torch.clamp(
            original_images + eta,
            NORM_MIN,
            NORM_MAX
        ).detach()
    
    return perturbed_images


def cw_attack(model, images, epsilon, c_value=1.0, steps=500):
    """Carlini-Wagner L2 Attack"""
    
    # Denormalize
    images_denorm = images * STD + MEAN
    images_denorm = torch.clamp(images_denorm, 0, 1)
    
    # Initialize w
    w = torch.zeros_like(images_denorm)
    for i in range(images_denorm.size(1)):
        channel_data = images_denorm[:, i:i+1, :, :]
        channel_data = torch.clamp(channel_data * 2 - 1, -0.999, 0.999)
        w[:, i:i+1, :, :] = 0.5 * torch.log((1 + channel_data) / (1 - channel_data))
    
    w.requires_grad = True
    optimizer = torch.optim.Adam([w], lr=0.01)
    
    best_perturbed = None
    best_loss = float('inf')
    
    for iteration in range(steps):
        optimizer.zero_grad()
        
        x_perturbed_denorm = torch.tanh(w) / 2 + 0.5
        x_perturbed_denorm = torch.clamp(x_perturbed_denorm, 0, 1)
        
        x_perturbed = (x_perturbed_denorm - MEAN) / STD
        x_perturbed = torch.clamp(x_perturbed, NORM_MIN, NORM_MAX)
        
        outputs = model(x_perturbed)
        ce_loss = nn.CrossEntropyLoss()(outputs, torch.argmax(outputs, dim=1))
        
        delta_norm = x_perturbed - images
        l2_loss = torch.sum(delta_norm ** 2, dim=[1, 2, 3])
        
        total_loss = (ce_loss + c_value * l2_loss.mean() / (224 * 224 * 3)).mean()
        
        total_loss.backward()
        optimizer.step()
        
        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_perturbed = x_perturbed.detach().clone()
    
    if best_perturbed is None:
        return images.clone()
    
    # Enforce epsilon constraint
    delta = best_perturbed - images
    norm = torch.norm(delta.view(delta.size(0), -1), p=2, dim=1, keepdim=True)
    norm = norm.view(delta.size(0), 1, 1, 1)
    
    mask = (norm > epsilon).float()
    delta = mask * (delta / norm) * epsilon + (1 - mask) * delta
    
    final_perturbed = torch.clamp(
        images + delta,
        NORM_MIN,
        NORM_MAX
    )
    
    return final_perturbed


# ==========================
# GENERATE ATTACK DATASETS
# ==========================

def generate_attack_dataset(attack_name, attack_fn, attack_kwargs):
    """
    Generate adversarial attack dataset.
    
    Args:
        attack_name: Name of attack (pgd/mim/cw)
        attack_fn: Attack function
        attack_kwargs: Keyword arguments for attack function
    
    Returns:
        attacked_images: Tensor [N, 3, 224, 224]
        noise_targets: Tensor [N, 3, 224, 224]
    """
    
    all_attacked = []
    all_noise = []
    
    print(f"\n🔄 Generating {attack_name.upper()} attack dataset...")
    
    for batch_idx, (images, labels) in enumerate(test_loader):
        
        images = images.to(device)
        labels = labels.to(device)
        
        # Generate attack
        attacked = attack_fn(
            model,
            images,
            labels,
            **attack_kwargs
        )
        
        # Compute noise (original - attacked in normalized space)
        noise = images - attacked
        
        all_attacked.append(attacked.cpu())
        all_noise.append(noise.cpu())
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  Processed {batch_idx * 32} / {len(test_dataset)} images")
    
    attacked_tensor = torch.cat(all_attacked, dim=0)
    noise_tensor = torch.cat(all_noise, dim=0)
    
    print(f"  ✅ Generated {len(attacked_tensor)} attacked images")
    
    return attacked_tensor, noise_tensor


# ==========================
# MAIN EXECUTION
# ==========================

os.makedirs("adversarial_datasets", exist_ok=True)

print("=" * 70)
print("📊 GENERATING ADVERSARIAL ATTACK DATASETS FOR EWC")
print("=" * 70)
print(f"Epsilon: {EPSILON}")
print(f"PGD Steps: {PGD_STEPS}")
print(f"MIM Steps: {MIM_STEPS}")
print(f"CW Steps: {CW_STEPS}")

# Task 2: PGD
print("\n" + "=" * 70)
print("Task 2: PGD Attack Dataset")
print("=" * 70)
pgd_attacked, pgd_noise = generate_attack_dataset(
    "pgd",
    pgd_attack,
    {'epsilon': EPSILON, 'steps': PGD_STEPS}
)
torch.save({
    'attacked': pgd_attacked,
    'noise': pgd_noise
}, "adversarial_datasets/pgd_attacks.pt")
print(f"  Saved to adversarial_datasets/pgd_attacks.pt")

# Task 3: MIM
print("\n" + "=" * 70)
print("Task 3: MIM Attack Dataset")
print("=" * 70)
mim_attacked, mim_noise = generate_attack_dataset(
    "mim",
    mim_attack,
    {'epsilon': EPSILON, 'steps': MIM_STEPS}
)
torch.save({
    'attacked': mim_attacked,
    'noise': mim_noise
}, "adversarial_datasets/mim_attacks.pt")
print(f"  Saved to adversarial_datasets/mim_attacks.pt")

# Task 4: CW
print("\n" + "=" * 70)
print("Task 4: CW Attack Dataset")
print("=" * 70)
cw_attacked, cw_noise = generate_attack_dataset(
    "cw",
    cw_attack,
    {'epsilon': EPSILON, 'c_value': 1.0, 'steps': CW_STEPS}
)
torch.save({
    'attacked': cw_attacked,
    'noise': cw_noise
}, "adversarial_datasets/cw_attacks.pt")
print(f"  Saved to adversarial_datasets/cw_attacks.pt")

# Summary
print("\n" + "=" * 70)
print("✅ DATASET GENERATION COMPLETE")
print("=" * 70)
print(f"PGD: {pgd_attacked.shape} attacked images, {pgd_noise.shape} noise targets")
print(f"MIM: {mim_attacked.shape} attacked images, {mim_noise.shape} noise targets")
print(f"CW:  {cw_attacked.shape} attacked images, {cw_noise.shape} noise targets")
print("\nAll datasets saved to adversarial_datasets/")
print("=" * 70)
