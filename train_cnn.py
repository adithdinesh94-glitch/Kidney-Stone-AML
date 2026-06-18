import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image
import time

# ==========================
# DEVICE
# ==========================

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print(f"Using device: {device}")

# ==========================
# CNN ARCHITECTURE (from paper)
# ==========================

class MalwareCNN(nn.Module):
    """
    CNN architecture based on malware classification paper
    Input: 64×64 grayscale images
    Output: 2 classes (Normal / Stone)
    """
    
    def __init__(self, num_classes=2):
        super(MalwareCNN, self).__init__()
        
        # Block 1: Conv -> LeakyReLU -> BatchNorm -> MaxPool
        self.conv1 = nn.Conv2d(1, 64, kernel_size=5, padding=2)
        self.relu1 = nn.LeakyReLU(negative_slope=0.01)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        
        # Block 2: Conv -> LeakyReLU -> BatchNorm -> MaxPool
        self.conv2 = nn.Conv2d(64, 128, kernel_size=5, padding=2)
        self.relu2 = nn.LeakyReLU(negative_slope=0.01)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(kernel_size=2)
        
        # Block 3: Conv -> LeakyReLU -> BatchNorm -> MaxPool
        self.conv3 = nn.Conv2d(128, 256, kernel_size=2, padding=1)
        self.relu3 = nn.LeakyReLU(negative_slope=0.01)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(kernel_size=2)
        
        # Dropout
        self.dropout1 = nn.Dropout(p=0.5)
        
        # Flatten → Dense layers
        self.fc1 = nn.Linear(256 * 8 * 8, 256)
        self.relu_fc1 = nn.ReLU()
        
        self.dropout2 = nn.Dropout(p=0.5)
        
        self.fc2 = nn.Linear(256, 128)
        self.relu_fc2 = nn.ReLU()
        
        self.fc3 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        # Block 1
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.bn1(x)
        x = self.pool1(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.bn2(x)
        x = self.pool2(x)
        
        # Block 3
        x = self.conv3(x)
        x = self.relu3(x)
        x = self.bn3(x)
        x = self.pool3(x)
        
        # Dropout
        x = self.dropout1(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Dense layers
        x = self.fc1(x)
        x = self.relu_fc1(x)
        
        x = self.dropout2(x)
        
        x = self.fc2(x)
        x = self.relu_fc2(x)
        
        x = self.fc3(x)
        
        return x

# ==========================
# CUSTOM DATASET LOADER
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

# No transform needed - GrayscaleMalwareDataset handles all preprocessing
train_dataset_raw = datasets.ImageFolder(
    root="dataset_split/train"
)

val_dataset_raw = datasets.ImageFolder(
    root="dataset_split/val"
)

test_dataset_raw = datasets.ImageFolder(
    root="dataset_split/test"
)

# Wrap with custom grayscale dataset
print("\n📊 Loading datasets...")
train_dataset = GrayscaleMalwareDataset(train_dataset_raw, apply_dct=False)
val_dataset = GrayscaleMalwareDataset(val_dataset_raw, apply_dct=False)
test_dataset = GrayscaleMalwareDataset(test_dataset_raw, apply_dct=False)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"Train samples: {len(train_dataset)}")
print(f"Val samples: {len(val_dataset)}")
print(f"Test samples: {len(test_dataset)}")
print(f"Classes: {train_dataset_raw.classes}")

# ==========================
# MODEL, OPTIMIZER, LOSS
# ==========================

model = MalwareCNN(num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

print(f"\n🧠 Model Summary:")
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# ==========================
# TRAINING LOOP
# ==========================

num_epochs = 50
best_val_acc = 0
patience = 10
patience_counter = 0

print("\n" + "="*60)
print("TRAINING STARTED")
print("="*60)

for epoch in range(num_epochs):
    
    # Training phase
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistics
        train_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
    
    train_loss = train_loss / len(train_loader)
    train_acc = 100 * train_correct / train_total
    
    # Validation phase
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    
    val_loss = val_loss / len(val_loader)
    val_acc = 100 * val_correct / val_total
    
    # Learning rate scheduling
    scheduler.step()
    
    # Print progress
    print(
        f"Epoch [{epoch+1}/{num_epochs}] | "
        f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
        f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
    )
    
    # Early stopping with best model checkpoint
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        # Save best model
        torch.save(model.state_dict(), "models/cnn_kidney_best.pth")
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

# Load best model
model.load_state_dict(torch.load("models/cnn_kidney_best.pth"))
model.eval()

test_correct = 0
test_total = 0
class_correct = [0, 0]
class_total = [0, 0]

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        
        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()
        
        for i in range(len(labels)):
            class_total[labels[i]] += 1
            if predicted[i] == labels[i]:
                class_correct[labels[i]] += 1

test_acc = 100 * test_correct / test_total

print(f"\n📊 Test Accuracy: {test_acc:.2f}%")
print(f"\n📈 Per-Class Accuracy:")
for i, class_name in enumerate(train_dataset_raw.classes):
    if class_total[i] > 0:
        acc = 100 * class_correct[i] / class_total[i]
        print(f"  {class_name}: {acc:.2f}% ({class_correct[i]}/{class_total[i]})")

print("\n" + "="*60)
print("✅ TRAINING COMPLETE")
print("="*60)
print(f"\nBest validation accuracy: {best_val_acc:.2f}%")
print(f"Test accuracy: {test_acc:.2f}%")
print(f"Model saved to: models/cnn_kidney_best.pth")
