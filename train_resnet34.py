import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets, models
from PIL import Image
import numpy as np
from tqdm import tqdm
import os

# ==========================
# DEVICE
# ==========================

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# ==========================
# CUSTOM DATASET
# ==========================

class GrayscaleMalwareDataset(torch.utils.data.Dataset):
    """
    Custom dataset that loads RGB images and converts to grayscale,
    resizes to 64×64
    """
    
    def __init__(self, dataset, apply_dct=False):
        self.dataset = dataset
        self.apply_dct = apply_dct
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        
        # Resize to 64×64 if needed
        if img.size != (64, 64):
            img = img.resize((64, 64), Image.Resampling.BILINEAR)
        
        # Convert PIL Image to grayscale
        img = img.convert('L')  # Convert to grayscale (single channel)
        
        # Convert PIL Image to numpy array
        img_np = np.array(img, dtype=np.float32)
        
        # Normalize to [0, 1]
        if img_np.max() > 1:
            img_np = img_np / 255.0
        
        # Optional: Apply Discrete Cosine Transform
        if self.apply_dct:
            from scipy.fftpack import dct
            # Apply 2D DCT
            img_np = dct(dct(img_np.T, axis=0).T, axis=1)
            # Normalize DCT output
            img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
        
        # Convert to tensor (add channel dimension)
        img_tensor = torch.from_numpy(img_np).unsqueeze(0)  # [1, 64, 64]
        
        return img_tensor, label

# ==========================
# DATA LOADING
# ==========================

print("\n📊 Loading datasets...")
train_dataset_raw = datasets.ImageFolder(root="dataset_split/train")
val_dataset_raw = datasets.ImageFolder(root="dataset_split/val")
test_dataset_raw = datasets.ImageFolder(root="dataset_split/test")

# Wrap with custom grayscale dataset
train_dataset = GrayscaleMalwareDataset(train_dataset_raw, apply_dct=False)
val_dataset = GrayscaleMalwareDataset(val_dataset_raw, apply_dct=False)
test_dataset = GrayscaleMalwareDataset(test_dataset_raw, apply_dct=False)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(val_dataset)}")
print(f"Test samples: {len(test_dataset)}")
print(f"Classes: {train_dataset_raw.classes}")

# ==========================
# LOAD PRETRAINED RESNET34
# ==========================

print("\n🧠 Loading pretrained ResNet34...")
model = models.resnet34(pretrained=True)

# Modify first conv layer to accept 1 channel (grayscale)
original_conv = model.conv1
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

# Initialize the new conv1 layer
with torch.no_grad():
    # Average the pretrained weights across RGB channels
    model.conv1.weight.copy_(original_conv.weight.mean(dim=1, keepdim=True))

# Modify final layer for 2 classes
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

model = model.to(device)

# Print model info
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n🧠 Model Summary:")
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# ==========================
# TRAINING SETUP
# ==========================

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-5)

num_epochs = 50
patience = 10
best_val_acc = 0
patience_counter = 0
best_model_path = "models/resnet34_kidney_best.pth"

# ==========================
# TRAINING LOOP
# ==========================

print("\n" + "="*60)
print("TRAINING STARTED")
print("="*60)

for epoch in range(num_epochs):
    # Training
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
    
    train_acc = 100 * train_correct / train_total
    train_loss /= len(train_loader)
    
    # Validation
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    
    val_acc = 100 * val_correct / val_total
    val_loss /= len(val_loader)
    
    scheduler.step()
    
    print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    
    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        torch.save(model.state_dict(), best_model_path)
        print(f"  ✅ Best model saved! Val Acc: {val_acc:.2f}%")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\n⏹️  Early stopping at epoch {epoch+1}")
            break

# ==========================
# TEST EVALUATION
# ==========================

print("\n" + "="*60)
print("EVALUATING ON TEST SET")
print("="*60)

model.load_state_dict(torch.load(best_model_path))
model.eval()

test_correct = 0
test_total = 0
class_correct = {0: 0, 1: 0}
class_total = {0: 0, 1: 0}

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        
        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()
        
        for i in range(len(labels)):
            class_total[labels[i].item()] += 1
            if predicted[i] == labels[i]:
                class_correct[labels[i].item()] += 1

test_acc = 100 * test_correct / test_total

print(f"\n📊 Test Accuracy: {test_acc:.2f}%")
print(f"\n📈 Per-Class Accuracy:")
for class_idx, class_name in enumerate(train_dataset_raw.classes):
    if class_total[class_idx] > 0:
        acc = 100 * class_correct[class_idx] / class_total[class_idx]
        print(f"  {class_name}: {acc:.2f}% ({class_correct[class_idx]}/{class_total[class_idx]})")

print("\n" + "="*60)
print("✅ TRAINING COMPLETE")
print("="*60)
print(f"\nBest validation accuracy: {best_val_acc:.2f}%")
print(f"Test accuracy: {test_acc:.2f}%")
print(f"Model saved to: {best_model_path}")
