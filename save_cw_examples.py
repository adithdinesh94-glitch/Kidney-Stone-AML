import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torchvision.utils import save_image
import numpy as np

# ==========================
# DEVICE
# ==========================

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)

# ==========================
# CREATE OUTPUT FOLDERS
# ==========================

os.makedirs("results/cw_examples", exist_ok=True)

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

# Load first image for visualization
image, label = dataset[0]
image = image.unsqueeze(0).to(device)

print(f"Image shape: {image.shape}")
print(f"Class: {label}")

# ==========================
# LOAD MODELS
# ==========================

# ResNet50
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

criterion = nn.CrossEntropyLoss()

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
    
    # Initialize w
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
# HELPER FUNCTION: Denormalize image
# ==========================

def denormalize(img):
    """Convert normalized image back to [0, 1] for visualization"""
    img = img * STD + MEAN
    img = torch.clamp(img, 0, 1)
    return img

# ==========================
# GENERATE VISUALIZATIONS
# ==========================

EPSILONS = [0.01, 0.03, 0.05, 0.10, 0.20, 0.30]
EPSILON_TO_C = {
    0.01: 0.1,
    0.03: 0.3,
    0.05: 0.5,
    0.10: 1.0,
    0.20: 2.0,
    0.30: 5.0
}

print("\n🎨 Generating CW Attack Visualizations...")

for idx, epsilon in enumerate(EPSILONS):
    
    c_value = EPSILON_TO_C[epsilon]
    
    print(f"  Epsilon = {epsilon} (c = {c_value})")
    
    # Generate attack
    attacked_image = cw_attack(
        resnet,
        image,
        torch.tensor([label]).to(device),
        epsilon=epsilon,
        c_value=c_value,
        steps=500
    )
    
    # Calculate perturbation (noise)
    noise = attacked_image - image
    
    # DnCNN recovery
    with torch.no_grad():
        noise_pred = dncnn(attacked_image)
        recovered_image = attacked_image - noise_pred
        recovered_image = torch.clamp(recovered_image, NORM_MIN, NORM_MAX)
    
    # Denormalize for saving
    original_denorm = denormalize(image)
    attacked_denorm = denormalize(attacked_image)
    noise_denorm = denormalize(noise)
    recovered_denorm = denormalize(recovered_image)
    
    # Save images
    # Format: 00_original.png, 01a_attacked_eps0.01.png, 01b_noise_eps0.01.png, 01c_recovered_eps0.01.png
    
    # Original (only save once)
    if idx == 0:
        save_image(
            original_denorm,
            f"results/cw_examples/00_original.png"
        )
    
    # Attacked
    save_image(
        attacked_denorm,
        f"results/cw_examples/{idx:02d}a_attacked_eps{epsilon:.2f}.png"
    )
    
    # Noise (amplified ×5 for visibility)
    noise_amplified = denormalize(noise * 5)
    noise_amplified = torch.clamp(noise_amplified, 0, 1)
    save_image(
        noise_amplified,
        f"results/cw_examples/{idx:02d}b_noise_eps{epsilon:.2f}.png"
    )
    
    # Recovered
    save_image(
        recovered_denorm,
        f"results/cw_examples/{idx:02d}c_recovered_eps{epsilon:.2f}.png"
    )

print("\n✅ CW Examples saved to results/cw_examples/")
print("   Files: 00_original.png")
print("          {idx}a_attacked_eps{ε}.png")
print("          {idx}b_noise_eps{ε}.png (×5 amplified)")
print("          {idx}c_recovered_eps{ε}.png")
