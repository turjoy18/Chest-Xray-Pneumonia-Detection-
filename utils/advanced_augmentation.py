"""
Advanced data augmentation techniques (MixUp, CutMix) and class balancing
Creative Feature 2: Advanced augmentation and class balancing strategies
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
import random


def mixup_data(x, y, alpha=1.0):
    """
    Apply MixUp augmentation
    
    Args:
        x (torch.Tensor): Batch of images
        y (torch.Tensor): Batch of labels
        alpha (float): MixUp hyperparameter (alpha > 0)
        
    Returns:
        tuple: (mixed images, y_a, y_b, lambda)
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """
    Compute loss for MixUp
    
    Args:
        criterion: Loss function
        pred (torch.Tensor): Model predictions
        y_a (torch.Tensor): Labels for first sample
        y_b (torch.Tensor): Labels for second sample
        lam (float): MixUp lambda parameter
        
    Returns:
        torch.Tensor: Mixed loss
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def cutmix_data(x, y, alpha=1.0):
    """
    Apply CutMix augmentation
    
    Args:
        x (torch.Tensor): Batch of images
        y (torch.Tensor): Batch of labels
        alpha (float): CutMix hyperparameter (alpha > 0)
        
    Returns:
        tuple: (mixed images, y_a, y_b, lambda)
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    # Generate random bounding box
    W, H = x.size(3), x.size(2)
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = np.int(W * cut_rat)
    cut_h = np.int(H * cut_rat)
    
    # Random center
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    # Clamp bounding box
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    # Apply CutMix
    x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
    
    # Adjust lambda to match pixel ratio
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    
    y_a, y_b = y, y[index]
    
    return x, y_a, y_b, lam


def cutmix_criterion(criterion, pred, y_a, y_b, lam):
    """
    Compute loss for CutMix
    
    Args:
        criterion: Loss function
        pred (torch.Tensor): Model predictions
        y_a (torch.Tensor): Labels for first sample
        y_b (torch.Tensor): Labels for second sample
        lam (float): CutMix lambda parameter
        
    Returns:
        torch.Tensor: Mixed loss
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    Paper: https://arxiv.org/abs/1708.02002
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        Initialize Focal Loss
        
        Args:
            alpha (float or list, optional): Weighting factor for each class
            gamma (float): Focusing parameter (gamma >= 0)
            reduction (str): Reduction method ('mean', 'sum', 'none')
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
        if alpha is not None:
            if isinstance(alpha, (float, int)):
                self.alpha = torch.tensor([alpha, 1 - alpha])
            elif isinstance(alpha, list):
                self.alpha = torch.tensor(alpha)
    
    def forward(self, inputs, targets):
        """
        Forward pass
        
        Args:
            inputs (torch.Tensor): Model predictions (logits)
            targets (torch.Tensor): True labels
            
        Returns:
            torch.Tensor: Focal loss
        """
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            ce_loss = alpha_t * ce_loss
        
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class WeightedCrossEntropyLoss(nn.Module):
    """
    Weighted Cross Entropy Loss for class imbalance
    """
    
    def __init__(self, class_weights):
        """
        Initialize Weighted Cross Entropy Loss
        
        Args:
            class_weights (torch.Tensor or list): Weight for each class
        """
        super(WeightedCrossEntropyLoss, self).__init__()
        if isinstance(class_weights, list):
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer('class_weights', class_weights)
    
    def forward(self, inputs, targets):
        """
        Forward pass
        
        Args:
            inputs (torch.Tensor): Model predictions (logits)
            targets (torch.Tensor): True labels
            
        Returns:
            torch.Tensor: Weighted cross entropy loss
        """
        # Ensure weights are on the same device as inputs
        weights = self.class_weights.to(inputs.device)
        return nn.functional.cross_entropy(
            inputs, targets, weight=weights
        )


def calculate_class_weights(dataloader, num_classes=2):
    """
    Calculate class weights based on inverse frequency
    
    Args:
        dataloader (DataLoader): Training data loader
        num_classes (int): Number of classes
        
    Returns:
        torch.Tensor: Class weights
    """
    class_counts = torch.zeros(num_classes)
    
    for _, labels in dataloader:
        for label in labels:
            class_counts[label] += 1
    
    total = class_counts.sum()
    class_weights = total / (num_classes * class_counts)
    
    # Normalize weights
    class_weights = class_weights / class_weights.sum() * num_classes
    
    return class_weights


def apply_augmentation_strategy(images, labels, strategy='none', alpha=1.0):
    """
    Apply augmentation strategy to a batch
    
    Args:
        images (torch.Tensor): Batch of images
        labels (torch.Tensor): Batch of labels
        strategy (str): Augmentation strategy ('none', 'mixup', 'cutmix')
        alpha (float): Augmentation hyperparameter
        
    Returns:
        tuple: (augmented_images, labels_a, labels_b, lam) or (images, labels, None, 1.0)
    """
    if strategy == 'mixup':
        return mixup_data(images, labels, alpha=alpha)
    elif strategy == 'cutmix':
        return cutmix_data(images, labels, alpha=alpha)
    else:
        return images, labels, None, 1.0


def compute_augmented_loss(criterion, predictions, labels_a, labels_b, lam, strategy='none'):
    """
    Compute loss for augmented data
    
    Args:
        criterion: Loss function
        predictions (torch.Tensor): Model predictions
        labels_a (torch.Tensor): First set of labels
        labels_b (torch.Tensor or None): Second set of labels (for MixUp/CutMix)
        lam (float): Mixing parameter
        strategy (str): Augmentation strategy
        
    Returns:
        torch.Tensor: Loss value
    """
    if strategy == 'mixup' and labels_b is not None:
        return mixup_criterion(criterion, predictions, labels_a, labels_b, lam)
    elif strategy == 'cutmix' and labels_b is not None:
        return cutmix_criterion(criterion, predictions, labels_a, labels_b, lam)
    else:
        return criterion(predictions, labels_a)

