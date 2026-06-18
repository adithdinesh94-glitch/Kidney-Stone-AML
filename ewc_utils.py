"""
Elastic Weight Consolidation (EWC) Utilities for Continual Learning

Enables DnCNN to learn multiple adversarial defense tasks sequentially
without catastrophic forgetting using Fisher Information Matrix.
"""

import torch
import torch.nn as nn
from collections import OrderedDict
from copy import deepcopy
import numpy as np


# ==========================
# FISHER COMPUTATION
# ==========================

def compute_fisher_matrix(model, dataloader, device, criterion=None, num_samples=None):
    """
    Compute diagonal Fisher Information Matrix for EWC.
    
    Fisher measures importance of each weight for the current task.
    High Fisher value = weight important for current task (protect during fine-tune).
    
    Robust variant: Computed on adversarial examples (not clean data).
    
    Args:
        model: PyTorch model (DnCNN)
        dataloader: DataLoader with (attacked_images, target_noise) pairs
        device: torch.device (cpu/mps/cuda)
        criterion: Loss function (default: MSELoss for DnCNN noise prediction)
        num_samples: Number of samples to compute Fisher on (None = all)
    
    Returns:
        fisher_dict: OrderedDict {param_name: fisher_importance_tensor}
    """
    
    model.eval()
    
    if criterion is None:
        criterion = nn.MSELoss()
    
    # Initialize Fisher dict
    fisher_dict = OrderedDict()
    for name, param in model.named_parameters():
        if param.requires_grad:
            fisher_dict[name] = torch.zeros_like(param.data)
    
    # Compute Fisher: F_i ≈ (∇L_i)²
    num_batches = 0
    
    for batch_idx, (images, targets) in enumerate(dataloader):
        
        if num_samples is not None and batch_idx >= num_samples:
            break
        
        images = images.to(device)
        targets = targets.to(device)
        
        # Forward pass
        outputs = model(images)
        
        # Loss
        loss = criterion(outputs, targets)
        
        # Backward pass
        model.zero_grad()
        loss.backward()
        
        # Accumulate squared gradients (diagonal Fisher approximation)
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                fisher_dict[name] += (param.grad.data ** 2)
        
        num_batches += 1
    
    # Normalize by number of batches
    if num_batches > 0:
        for name in fisher_dict:
            fisher_dict[name] /= num_batches
    
    return fisher_dict


# ==========================
# EWC MODEL WRAPPER
# ==========================

class EWCModel(nn.Module):
    """
    DnCNN model with EWC support for continual learning.
    
    Stores:
    - Current model weights
    - Previous task weights (θ*)
    - Fisher Information Matrices for each task
    - Lambda (EWC regularization strength)
    """
    
    def __init__(self, model, lambda_ewc=10.0):
        """
        Args:
            model: DnCNN model
            lambda_ewc: EWC penalty weight (λ in EWC paper)
        """
        super().__init__()
        
        self.model = model
        self.lambda_ewc = lambda_ewc
        
        # Store previous task weights and Fisher matrices
        self.previous_weights = OrderedDict()
        self.fisher_matrices = OrderedDict()  # List of Fisher dicts (one per task)
        
        self.task_id = 0
    
    def forward(self, x):
        """Standard forward pass"""
        return self.model(x)
    
    def register_task_weights(self):
        """
        Save current model weights as reference for next task.
        Call this after completing training on a task.
        """
        self.previous_weights = OrderedDict()
        for name, param in self.model.named_parameters():
            self.previous_weights[name] = param.data.clone()
    
    def register_fisher_matrix(self, fisher_dict):
        """
        Register Fisher Information Matrix for current task.
        
        Args:
            fisher_dict: {param_name: fisher_importance_tensor}
        """
        self.fisher_matrices[f"task_{self.task_id}"] = fisher_dict
        self.task_id += 1
    
    def compute_ewc_loss(self):
        """
        Compute EWC regularization loss.
        
        EWC Loss = (λ/2) × Σ_i F_i × (θ_i - θ*_i)²
        
        where:
        - F_i: Fisher importance for parameter i
        - θ_i: current weight
        - θ*_i: previous task weight
        - λ: regularization strength
        
        Returns:
            ewc_loss: Scalar tensor (0 if no previous tasks)
        """
        
        if len(self.fisher_matrices) == 0:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        
        ewc_loss = 0.0
        
        # Iterate over all tasks (accumulate EWC penalties)
        for task_name, fisher_dict in self.fisher_matrices.items():
            
            # Get task index (extract number from "task_0", etc.)
            task_idx = int(task_name.split('_')[1])
            
            # Get weights at start of this task (stored when we moved to next task)
            # We need reference weights - use the earliest stored weights
            for name, param in self.model.named_parameters():
                if name in fisher_dict and name in self.previous_weights:
                    
                    fisher = fisher_dict[name]
                    prev_weight = self.previous_weights[name]
                    
                    # EWC penalty: (λ/2) × F_i × (θ_i - θ*_i)²
                    ewc_loss += (fisher * (param - prev_weight) ** 2).sum()
        
        ewc_loss = (self.lambda_ewc / 2) * ewc_loss
        
        return ewc_loss
    
    def get_model(self):
        """Return the underlying DnCNN model"""
        return self.model
    
    def state_dict(self):
        """Return model state dict for saving"""
        return self.model.state_dict()
    
    def load_state_dict(self, state_dict, strict=True):
        """Load model state dict"""
        return self.model.load_state_dict(state_dict, strict=strict)


# ==========================
# DNCNN MODEL DEFINITION
# ==========================

class DnCNN(nn.Module):
    """
    Denoising CNN for adversarial perturbation removal.
    
    Architecture:
    - Input: 3 channels (RGB image with noise)
    - 17 convolutional layers
    - LeakyReLU activations
    - Batch normalization
    - Output: 3 channels (predicted noise)
    """
    
    def __init__(self, depth=17, channels=32, image_channels=3):
        super().__init__()
        
        layers = []
        
        # First layer: Conv + ReLU
        layers.append(nn.Conv2d(image_channels, channels, 3, padding=1))
        layers.append(nn.ReLU(inplace=True))
        
        # Middle layers: Conv + BatchNorm + ReLU
        for _ in range(depth - 2):
            layers.append(nn.Conv2d(channels, channels, 3, padding=1))
            layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))
        
        # Last layer: Conv
        layers.append(nn.Conv2d(channels, image_channels, 3, padding=1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


# ==========================
# METRICS & ANALYSIS
# ==========================

def compute_fisher_statistics(fisher_dict, topk=10):
    """
    Analyze Fisher Information Matrix.
    
    Returns:
        stats: Dictionary with Fisher statistics
        top_layers: Top K most important layers
    """
    
    stats = {}
    layer_importance = {}
    
    for name, fisher_values in fisher_dict.items():
        mean_fisher = fisher_values.mean().item()
        max_fisher = fisher_values.max().item()
        
        stats[name] = {'mean': mean_fisher, 'max': max_fisher}
        layer_importance[name] = mean_fisher
    
    # Top K most important layers
    sorted_layers = sorted(layer_importance.items(), key=lambda x: x[1], reverse=True)
    top_layers = sorted_layers[:topk]
    
    return stats, top_layers


def compute_forgetting_metric(accuracy_before, accuracy_after):
    """
    Compute forgetting metric.
    
    Forgetting = Accuracy(Task T before learning Task T+1)
               - Accuracy(Task T after learning Task T+1)
    
    Higher forgetting = worse (should be close to 0).
    
    Args:
        accuracy_before: Float (0-100)
        accuracy_after: Float (0-100)
    
    Returns:
        forgetting: Float (0-100)
    """
    return accuracy_before - accuracy_after


def compute_transfer_metrics(acc_with_task1, acc_without_task1):
    """
    Compute forward transfer metric.
    
    Forward Transfer = Acc(Task2 with Task1 help) - Acc(Task2 from scratch)
    
    Positive = Task 1 helps Task 2
    Negative = Task 1 hurts Task 2
    
    Args:
        acc_with_task1: Accuracy of Task2 with Task1 training
        acc_without_task1: Accuracy of Task2 from scratch
    
    Returns:
        forward_transfer: Float
    """
    return acc_with_task1 - acc_without_task1
