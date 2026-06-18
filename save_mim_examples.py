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
# CREATE OUTPUT FOLDERS
# ==========================

os.makedirs("results/mim_examples", exist_ok=True)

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

# Load first image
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
        map_location=device
    )
)

dncnn.eval()

criterion = nn.CrossEntropyLoss()

# ==========================
# NORMALIZATION / DENORMALIZATION
# ==========================

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

NORM_MIN = (0 - MEAN) / STD
NORM_MAX = (1 - MEAN) / STD

mean_cpu = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std_cpu = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def denormalize(img):
    """Convert normalized image back to [0, 1]"""
    img = img.cpu()
    img = img.squeeze(0)
    img = img * std_cpu + mean_cpu
    return torch.clamp(img, 0, 1)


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
# PARAMETERS
# ==========================

STEPS = 40
MOMENTUM = 1.0
EPSILONS = [0.01, 0.03, 0.05, 0.10, 0.20, 0.30]

print("\n🔹 Saving MIM Examples (All Epsilons)")

# ==========================
# SAVE ORIGINAL IMAGE
# ==========================

save_image(
    denormalize(image),
    "results/mim_examples/00_original.png"
)

print("✅ Saved: 00_original.png\n")

# ==========================
# GENERATE AND SAVE MIM EXAMPLES
# ==========================

target = torch.tensor([label], device=device)

for eps_idx, epsilon in enumerate(EPSILONS, start=1):

    print(f"Processing Epsilon = {epsilon:.2f}")
    print("-" * 50)

    # Generate MIM attack
    attacked = mim_attack(
        resnet,
        image.clone(),
        target,
        epsilon,
        STEPS,
        MOMENTUM
    )

    # Predict with ResNet50 before defense
    with torch.no_grad():
        output_attacked = resnet(attacked)
        pred_attacked = output_attacked.argmax(1).item()

    # Predict noise with DnCNN
    with torch.no_grad():
        predicted_noise = dncnn(attacked)

    # Recover image
    recovered = attacked - predicted_noise

    # Predict with ResNet50 after defense
    with torch.no_grad():
        output_recovered = resnet(recovered)
        pred_recovered = output_recovered.argmax(1).item()

    # Save attacked image
    filename_attacked = f"0{eps_idx}a_attacked_eps{epsilon:.2f}.png"
    save_image(
        denormalize(attacked),
        f"results/mim_examples/{filename_attacked}"
    )

    # Save predicted noise (visualized)
    noise_vis = torch.abs(predicted_noise)
    noise_vis = noise_vis * 5  # Amplify for visibility
    noise_vis = torch.clamp(noise_vis, 0, 1)

    filename_noise = f"0{eps_idx}b_noise_eps{epsilon:.2f}.png"
    save_image(
        noise_vis.cpu().squeeze(0),
        f"results/mim_examples/{filename_noise}"
    )

    # Save recovered image
    filename_recovered = f"0{eps_idx}c_recovered_eps{epsilon:.2f}.png"
    save_image(
        denormalize(recovered),
        f"results/mim_examples/{filename_recovered}"
    )

    # Print results
    correct_attacked = "✅" if pred_attacked == label else "❌"
    correct_recovered = "✅" if pred_recovered == label else "❌"

    print(f"  Original Pred:    {label}")
    print(f"  Attacked Pred:    {pred_attacked} {correct_attacked}")
    print(f"  Recovered Pred:   {pred_recovered} {correct_recovered}")
    print()

print("=" * 50)
print("✅ All visualizations saved to: results/mim_examples/")
print("=" * 50)
print("\nVisualization naming convention:")
print("  00_original.png                    - Original clean image")
print("  0{i}a_attacked_eps{eps}.png       - MIM attacked image")
print("  0{i}b_noise_eps{eps}.png          - Predicted perturbation (amplified)")
print("  0{i}c_recovered_eps{eps}.png      - Image after DnCNN denoising")
