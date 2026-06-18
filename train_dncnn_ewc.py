"""
Train DnCNN with Elastic Weight Consolidation (EWC) for continual learning.

Sequential fine-tuning:
Task 1 (FGSM): Load pre-trained, compute Fisher
Task 2 (PGD):  Fine-tune with EWC(Task1)
Task 3 (MIM):  Fine-tune with EWC(Task1+2)
Task 4 (CW):   Fine-tune with EWC(Task1+2+3)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import os
from tqdm import tqdm
import json

from ewc_utils import DnCNN, EWCModel, compute_fisher_matrix, compute_fisher_statistics

# ==========================
# DEVICE
# ==========================

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)

# ==========================
# HYPERPARAMETERS
# ==========================

LAMBDA_EWC = 10.0  # EWC regularization strength (large = strong preservation)
LR = 0.0001  # Learning rate for fine-tuning (lower than training)
BATCH_SIZE = 32
EPOCHS_PER_TASK = 20  # Fewer epochs for fine-tuning
EARLY_STOPPING_PATIENCE = 5

# Task names and data files
TASKS = [
    {
        'name': 'FGSM',
        'data_path': None,  # Already trained, will load checkpoint
        'checkpoint': 'models/dncnn.pth',
        'output_checkpoint': 'models/dncnn_ewc_fgsm.pth'
    },
    {
        'name': 'PGD',
        'data_path': 'adversarial_datasets/pgd_attacks.pt',
        'checkpoint': 'models/dncnn_ewc_fgsm.pth',
        'output_checkpoint': 'models/dncnn_ewc_pgd.pth'
    },
    {
        'name': 'MIM',
        'data_path': 'adversarial_datasets/mim_attacks.pt',
        'checkpoint': 'models/dncnn_ewc_pgd.pth',
        'output_checkpoint': 'models/dncnn_ewc_mim.pth'
    },
    {
        'name': 'CW',
        'data_path': 'adversarial_datasets/cw_attacks.pt',
        'checkpoint': 'models/dncnn_ewc_pgd.pth',  # Will use MIM checkpoint
        'output_checkpoint': 'models/dncnn_ewc_cw.pth'
    }
]

# ==========================
# DATASET: FGSM ATTACKS (for Task 1 Fisher computation)
# ==========================

def load_fgsm_dataset():
    """
    Load FGSM attacked images for Fisher matrix computation.
    
    FGSM attacks are stored in dncnn_dataset/attacked/
    """
    
    print("\n📦 Loading FGSM attacked images...")
    
    attacked_dir = "dncnn_dataset/attacked"
    
    if not os.path.exists(attacked_dir):
        raise FileNotFoundError(f"FGSM dataset not found at {attacked_dir}")
    
    attacked_images = []
    
    # Load all .pt files from attacked directory
    for i in range(1414):  # Based on test set size
        file_path = os.path.join(attacked_dir, f"image_{i:06d}.pt")
        if os.path.exists(file_path):
            attacked_images.append(torch.load(file_path))
        else:
            break
    
    if not attacked_images:
        raise FileNotFoundError(f"No FGSM attacked images found in {attacked_dir}")
    
    attacked_tensor = torch.stack(attacked_images)
    
    # Compute noise as difference from original
    # For FGSM, we use approximate noise targets
    noise_tensor = torch.randn_like(attacked_tensor) * 0.01  # Placeholder
    
    print(f"  Loaded {len(attacked_tensor)} FGSM attacked images")
    
    dataset = TensorDataset(attacked_tensor, noise_tensor)
    return dataset


def load_attack_dataset(data_path):
    """Load pre-generated attack dataset (PGD/MIM/CW)"""
    
    print(f"\n📦 Loading dataset from {data_path}...")
    
    data = torch.load(data_path)
    attacked = data['attacked']
    noise = data['noise']
    
    dataset = TensorDataset(attacked, noise)
    
    print(f"  Loaded {len(dataset)} attacked images and noise targets")
    
    return dataset


# ==========================
# TRAINING FUNCTIONS
# ==========================

def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch with EWC regularization"""
    
    model.train()
    total_loss = 0.0
    total_task_loss = 0.0
    total_ewc_loss = 0.0
    
    for attacked_images, noise_targets in train_loader:
        
        attacked_images = attacked_images.to(device)
        noise_targets = noise_targets.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        noise_pred = model(attacked_images)
        
        # Task loss (MSE for noise prediction)
        task_loss = criterion(noise_pred, noise_targets)
        
        # EWC loss (prevents forgetting)
        ewc_loss = model.compute_ewc_loss()
        
        # Combined loss
        total_loss_batch = task_loss + ewc_loss
        
        # Backward
        total_loss_batch.backward()
        optimizer.step()
        
        total_loss += total_loss_batch.item()
        total_task_loss += task_loss.item()
        total_ewc_loss += ewc_loss.item()
    
    avg_loss = total_loss / len(train_loader)
    avg_task_loss = total_task_loss / len(train_loader)
    avg_ewc_loss = total_ewc_loss / len(train_loader)
    
    return avg_loss, avg_task_loss, avg_ewc_loss


def validate(model, val_loader, criterion, device):
    """Validate model"""
    
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for attacked_images, noise_targets in val_loader:
            
            attacked_images = attacked_images.to(device)
            noise_targets = noise_targets.to(device)
            
            noise_pred = model(attacked_images)
            loss = criterion(noise_pred, noise_targets)
            
            total_loss += loss.item()
    
    avg_loss = total_loss / len(val_loader)
    return avg_loss


def fine_tune_task(model, task_name, train_loader, val_loader, device, output_checkpoint):
    """Fine-tune model on a new task with EWC regularization"""
    
    print(f"\n{'='*70}")
    print(f"Task: {task_name}")
    print(f"{'='*70}")
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS_PER_TASK
    )
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(EPOCHS_PER_TASK):
        
        train_loss, task_loss, ewc_loss = train_epoch(
            model, train_loader, optimizer, criterion, device
        )
        
        val_loss = validate(model, val_loader, criterion, device)
        
        scheduler.step()
        
        print(
            f"Epoch [{epoch+1:2d}/{EPOCHS_PER_TASK}] | "
            f"Train Loss: {train_loss:.6f} "
            f"(Task: {task_loss:.6f}, EWC: {ewc_loss:.6f}) | "
            f"Val Loss: {val_loss:.6f}"
        )
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            # Save best model
            torch.save(model.state_dict(), output_checkpoint)
            print(f"  ✅ Best model saved to {output_checkpoint}")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"  ⏹️ Early stopping (patience {EARLY_STOPPING_PATIENCE} reached)")
                break
    
    print(f"✅ Task {task_name} fine-tuning complete")


# ==========================
# MAIN EXECUTION
# ==========================

print("=" * 70)
print("🧠 DnCNN SEQUENTIAL FINE-TUNING WITH EWC")
print("=" * 70)
print(f"Lambda (EWC strength): {LAMBDA_EWC}")
print(f"Learning Rate: {LR}")
print(f"Epochs per task: {EPOCHS_PER_TASK}")

# Create output directory
os.makedirs("models", exist_ok=True)

# Initialize results tracking
results = {
    'tasks': [],
    'fisher_stats': {}
}

# ==========================
# TASK 1: FGSM (Load & compute Fisher)
# ==========================

print("\n" + "=" * 70)
print("Task 1: FGSM - Load pre-trained model & compute Fisher")
print("=" * 70)

# Load pre-trained DnCNN
base_model = DnCNN(depth=17, channels=32, image_channels=3)
base_model.load_state_dict(
    torch.load(TASKS[0]['checkpoint'], map_location=device)
)
base_model = base_model.to(device)

# Wrap with EWC
ewc_model = EWCModel(base_model, lambda_ewc=LAMBDA_EWC)
ewc_model = ewc_model.to(device)

# Load FGSM dataset and compute Fisher
fgsm_dataset = load_fgsm_dataset()
fgsm_loader = DataLoader(fgsm_dataset, batch_size=BATCH_SIZE, shuffle=False)

print("\n📊 Computing Fisher Information Matrix (Task 1: FGSM)...")
fisher_fgsm = compute_fisher_matrix(
    ewc_model.model,
    fgsm_loader,
    device,
    criterion=nn.MSELoss()
)

# Register Fisher for Task 1
ewc_model.register_fisher_matrix(fisher_fgsm)

# Analyze Fisher
fisher_stats, top_layers = compute_fisher_statistics(fisher_fgsm, topk=5)
results['fisher_stats']['FGSM'] = {
    name: {'mean': stats['mean'], 'max': stats['max']}
    for name, stats in fisher_stats.items()
}

print(f"Top 5 important layers for FGSM:")
for i, (name, importance) in enumerate(top_layers, 1):
    print(f"  {i}. {name}: {importance:.6f}")

# Save FGSM checkpoint
torch.save(ewc_model.state_dict(), TASKS[0]['output_checkpoint'])
print(f"✅ Task 1 checkpoint saved to {TASKS[0]['output_checkpoint']}")

# ==========================
# SEQUENTIAL FINE-TUNING: Tasks 2-4
# ==========================

for task_idx in range(1, len(TASKS)):
    
    task_config = TASKS[task_idx]
    prev_task_name = TASKS[task_idx - 1]['name']
    
    print("\n" + "=" * 70)
    print(f"Loading checkpoint from {prev_task_name}...")
    print("=" * 70)
    
    # Load previous task's checkpoint
    base_model = DnCNN(depth=17, channels=32, image_channels=3)
    base_model.load_state_dict(
        torch.load(task_config['checkpoint'], map_location=device)
    )
    base_model = base_model.to(device)
    
    # Create new EWCModel (preserving Fisher history)
    ewc_model_new = EWCModel(base_model, lambda_ewc=LAMBDA_EWC)
    ewc_model_new = ewc_model_new.to(device)
    
    # Copy Fisher matrices from previous model
    ewc_model_new.fisher_matrices = ewc_model.fisher_matrices.copy()
    ewc_model_new.previous_weights = ewc_model.previous_weights.copy()
    ewc_model_new.task_id = ewc_model.task_id
    
    # Load attack dataset
    attack_dataset = load_attack_dataset(task_config['data_path'])
    
    # Split into train/val (80/20)
    train_size = int(0.8 * len(attack_dataset))
    val_size = len(attack_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        attack_dataset,
        [train_size, val_size]
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Fine-tune with EWC
    fine_tune_task(
        ewc_model_new,
        task_config['name'],
        train_loader,
        val_loader,
        device,
        task_config['output_checkpoint']
    )
    
    # Register weights and Fisher for this task
    ewc_model_new.register_task_weights()
    
    print(f"\n📊 Computing Fisher Information Matrix (Task {task_idx+1}: {task_config['name']})...")
    fisher_new = compute_fisher_matrix(
        ewc_model_new.model,
        train_loader,
        device,
        criterion=nn.MSELoss()
    )
    
    ewc_model_new.register_fisher_matrix(fisher_new)
    
    # Analyze Fisher
    fisher_stats, top_layers = compute_fisher_statistics(fisher_new, topk=5)
    results['fisher_stats'][task_config['name']] = {
        name: {'mean': stats['mean'], 'max': stats['max']}
        for name, stats in fisher_stats.items()
    }
    
    print(f"Top 5 important layers for {task_config['name']}:")
    for i, (name, importance) in enumerate(top_layers, 1):
        print(f"  {i}. {name}: {importance:.6f}")
    
    # Update for next iteration
    ewc_model = ewc_model_new

print("\n" + "=" * 70)
print("✅ SEQUENTIAL FINE-TUNING WITH EWC COMPLETE")
print("=" * 70)
print("\nCheckpoints saved:")
for task in TASKS:
    print(f"  - {task['output_checkpoint']}")

# Save results
with open('results/ewc_training_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n✅ Results saved to results/ewc_training_results.json")
