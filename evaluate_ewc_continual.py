"""
Evaluate DnCNN continual learning with EWC.

Metrics:
- Task retention: How well Task 1 is retained after learning Task 2-4
- New task learning: How well new tasks are learned
- Forgetting: Accuracy drop on previous tasks
- Forward/Backward transfer: How tasks help/hurt each other
- Multi-task robustness: Single model defends all 4 attack types
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import os
import json
from tqdm import tqdm

from ewc_utils import DnCNN

# ==========================
# DEVICE
# ==========================

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)

# ==========================
# LOAD DATASETS
# ==========================

def load_fgsm_dataset():
    """Load FGSM attacked images"""
    print("Loading FGSM dataset...")
    attacked_dir = "dncnn_dataset/attacked"
    attacked_images = []
    
    for i in range(1414):
        file_path = os.path.join(attacked_dir, f"image_{i:06d}.pt")
        if os.path.exists(file_path):
            attacked_images.append(torch.load(file_path))
        else:
            break
    
    attacked_tensor = torch.stack(attacked_images)
    noise_tensor = torch.randn_like(attacked_tensor) * 0.01
    
    return TensorDataset(attacked_tensor, noise_tensor)


def load_attack_dataset(data_path):
    """Load pre-generated attack dataset"""
    print(f"Loading {data_path}...")
    data = torch.load(data_path)
    attacked = data['attacked']
    noise = data['noise']
    return TensorDataset(attacked, noise)


# ==========================
# EVALUATION FUNCTIONS
# ==========================

def evaluate_model(model, dataloader, device, criterion=None):
    """
    Evaluate model on a dataset.
    
    Returns:
        loss: Average MSE loss
        snr: Signal-to-Noise Ratio (higher = better)
    """
    
    if criterion is None:
        criterion = nn.MSELoss()
    
    model.eval()
    total_loss = 0.0
    total_snr = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for attacked_images, noise_targets in dataloader:
            
            attacked_images = attacked_images.to(device)
            noise_targets = noise_targets.to(device)
            
            # Forward pass
            noise_pred = model(attacked_images)
            
            # Loss
            loss = criterion(noise_pred, noise_targets)
            total_loss += loss.item()
            
            # SNR: ratio of signal power to noise power
            # Higher SNR = better denoising
            signal_power = torch.mean(noise_targets ** 2, dim=[1, 2, 3])
            pred_error = noise_pred - noise_targets
            error_power = torch.mean(pred_error ** 2, dim=[1, 2, 3])
            
            snr = 10 * torch.log10(signal_power / (error_power + 1e-8))
            total_snr += snr.mean().item()
            
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    avg_snr = total_snr / num_batches
    
    return avg_loss, avg_snr


# ==========================
# LOAD CHECKPOINTS
# ==========================

checkpoints = {
    'FGSM': 'models/dncnn_ewc_fgsm.pth',
    'PGD': 'models/dncnn_ewc_pgd.pth',
    'MIM': 'models/dncnn_ewc_mim.pth',
    'CW': 'models/dncnn_ewc_cw.pth'
}

# ==========================
# LOAD ALL DATASETS
# ==========================

print("\n" + "=" * 70)
print("📦 LOADING DATASETS")
print("=" * 70)

datasets_dict = {
    'FGSM': load_fgsm_dataset(),
    'PGD': load_attack_dataset('adversarial_datasets/pgd_attacks.pt'),
    'MIM': load_attack_dataset('adversarial_datasets/mim_attacks.pt'),
    'CW': load_attack_dataset('adversarial_datasets/cw_attacks.pt')
}

dataloaders = {
    name: DataLoader(dataset, batch_size=32, shuffle=False)
    for name, dataset in datasets_dict.items()
}

print("✅ All datasets loaded")

# ==========================
# EVALUATION
# ==========================

print("\n" + "=" * 70)
print("🧪 EVALUATING EWC CONTINUAL LEARNING")
print("=" * 70)

# Initialize results
eval_results = {
    'accuracy_matrix': {},  # [task_checkpoint][eval_task] -> metrics
    'forgetting_metrics': {},
    'multi_task_performance': {}
}

# For each checkpoint (model after each task)
for task_name, checkpoint_path in checkpoints.items():
    
    if not os.path.exists(checkpoint_path):
        print(f"⚠️  Checkpoint not found: {checkpoint_path}")
        continue
    
    print(f"\n{'='*70}")
    print(f"Evaluating Model After Task: {task_name}")
    print(f"{'='*70}")
    
    # Load checkpoint
    model = DnCNN(depth=17, channels=32, image_channels=3)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    
    eval_results['accuracy_matrix'][task_name] = {}
    
    # Evaluate on all tasks
    for eval_task_name, dataloader in dataloaders.items():
        
        loss, snr = evaluate_model(model, dataloader, device)
        
        eval_results['accuracy_matrix'][task_name][eval_task_name] = {
            'loss': loss,
            'snr': snr
        }
        
        print(f"  {eval_task_name:6s}: Loss={loss:.6f}, SNR={snr:7.2f} dB")

# ==========================
# COMPUTE FORGETTING METRICS
# ==========================

print("\n" + "=" * 70)
print("📊 FORGETTING ANALYSIS")
print("=" * 70)

print("\nForgetting metric = SNR(Task T at end of Task T) - SNR(Task T after learning new tasks)")
print("(Lower = less forgetting, closer to 0 is better)\n")

task_order = ['FGSM', 'PGD', 'MIM', 'CW']

for i, task in enumerate(task_order):
    
    # Original SNR for this task (at its own checkpoint)
    original_snr = eval_results['accuracy_matrix'][task][task]['snr']
    
    print(f"\nTask {task} (checkpoint: {task}):")
    print(f"  Original SNR: {original_snr:.2f} dB")
    
    # Check SNR on this task at later checkpoints
    for later_task in task_order[i+1:]:
        later_snr = eval_results['accuracy_matrix'][later_task][task]['snr']
        forgetting = original_snr - later_snr
        
        eval_results['forgetting_metrics'][f"{task}_after_{later_task}"] = forgetting
        
        print(f"  SNR after learning {later_task:4s}: {later_snr:7.2f} dB (Forgetting: {forgetting:+.2f} dB)")

# ==========================
# MULTI-TASK EVALUATION
# ==========================

print("\n" + "=" * 70)
print("🎯 MULTI-TASK ROBUSTNESS")
print("=" * 70)

print("\nCan the final model (after all tasks) defend all attack types?\n")

# Final model (after CW task)
final_model = DnCNN(depth=17, channels=32, image_channels=3)
final_model.load_state_dict(torch.load(checkpoints['CW'], map_location=device))
final_model = final_model.to(device)

print("Final DnCNN Model Performance on All Attack Types:")
print("-" * 70)

total_snr = 0
for task_name, dataloader in dataloaders.items():
    loss, snr = evaluate_model(final_model, dataloader, device)
    eval_results['multi_task_performance'][task_name] = {
        'loss': loss,
        'snr': snr
    }
    
    print(f"  {task_name:6s}: SNR={snr:7.2f} dB, Loss={loss:.6f}")
    total_snr += snr

avg_snr = total_snr / len(dataloaders)
print("-" * 70)
print(f"  Average SNR across all attacks: {avg_snr:.2f} dB")

eval_results['multi_task_performance']['average_snr'] = avg_snr

# ==========================
# ACCURACY MATRIX VISUALIZATION
# ==========================

print("\n" + "=" * 70)
print("📈 ACCURACY MATRIX (SNR in dB)")
print("=" * 70)
print("\nRows: Model after Task | Columns: Evaluated on Task\n")

# Print header
print("              ", end="")
for task in task_order:
    print(f"{task:>12s}", end="")
print()

# Print matrix
for checkpoint_task in task_order:
    if checkpoint_task not in eval_results['accuracy_matrix']:
        continue
    
    print(f"{checkpoint_task:12s} ", end="")
    
    for eval_task in task_order:
        if eval_task in eval_results['accuracy_matrix'][checkpoint_task]:
            snr = eval_results['accuracy_matrix'][checkpoint_task][eval_task]['snr']
            print(f"{snr:12.2f}", end="")
        else:
            print(f"{'N/A':>12s}", end="")
    print()

# ==========================
# SAVE RESULTS
# ==========================

os.makedirs('results', exist_ok=True)

with open('results/ewc_evaluation_results.json', 'w') as f:
    json.dump(eval_results, f, indent=2)

print("\n" + "=" * 70)
print("✅ EVALUATION COMPLETE")
print("=" * 70)
print(f"\nResults saved to results/ewc_evaluation_results.json")

# ==========================
# SUMMARY
# ==========================

print("\n" + "=" * 70)
print("📋 SUMMARY")
print("=" * 70)

print("\n1. TASK RETENTION (Preventing Catastrophic Forgetting):")
if 'FGSM_after_CW' in eval_results['forgetting_metrics']:
    fgsm_forgetting = eval_results['forgetting_metrics']['FGSM_after_CW']
    print(f"   FGSM forgetting after learning all tasks: {fgsm_forgetting:.2f} dB")
    if fgsm_forgetting < 1.0:
        print("   ✅ Excellent: FGSM defense well-preserved")
    elif fgsm_forgetting < 3.0:
        print("   ✓ Good: Some forgetting but acceptable")
    else:
        print("   ⚠️  Warning: Significant forgetting detected")

print("\n2. NEW TASK LEARNING:")
for i, task in enumerate(task_order[1:], 1):
    snr = eval_results['accuracy_matrix'][task][task]['snr']
    print(f"   Task {task}: SNR = {snr:.2f} dB (at checkpoint)")

print("\n3. MULTI-TASK ROBUSTNESS (Final model on all attacks):")
print(f"   Average SNR: {eval_results['multi_task_performance'].get('average_snr', 0):.2f} dB")

print("\n" + "=" * 70)
