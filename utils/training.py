"""
Training pipeline for pneumonia detection
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
import numpy as np
from tqdm import tqdm
import os

from utils.metrics import evaluate_model
from utils.advanced_augmentation import (
    apply_augmentation_strategy, compute_augmented_loss,
    FocalLoss, WeightedCrossEntropyLoss, calculate_class_weights
)


class Trainer:
    """
    Training class for pneumonia detection model
    """
    
    def __init__(self, model, train_loader, val_loader, device, 
                 use_advanced_aug=False, aug_strategy='mixup', aug_alpha=1.0,
                 use_focal_loss=False, use_weighted_loss=False, class_weights=None,
                 learning_rate=1e-4, weight_decay=1e-4, scheduler_type='plateau'):
        """
        Initialize trainer
        
        Args:
            model (nn.Module): Model to train
            train_loader (DataLoader): Training data loader
            val_loader (DataLoader): Validation data loader
            device (str): Device to train on
            use_advanced_aug (bool): Whether to use advanced augmentation
            aug_strategy (str): Augmentation strategy ('mixup' or 'cutmix')
            aug_alpha (float): Augmentation hyperparameter
            use_focal_loss (bool): Whether to use focal loss
            use_weighted_loss (bool): Whether to use weighted loss
            class_weights (torch.Tensor, optional): Class weights for weighted loss
            learning_rate (float): Learning rate
            weight_decay (float): Weight decay for regularization
            scheduler_type (str): Learning rate scheduler type ('plateau' or 'step')
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.use_advanced_aug = use_advanced_aug
        self.aug_strategy = aug_strategy
        self.aug_alpha = aug_alpha
        
        # Setup loss function
        if use_focal_loss:
            self.criterion = FocalLoss(alpha=class_weights, gamma=2.0)
        elif use_weighted_loss and class_weights is not None:
            # Move class weights to device before creating loss function
            if isinstance(class_weights, torch.Tensor):
                class_weights = class_weights.to(device)
            self.criterion = WeightedCrossEntropyLoss(class_weights)
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        # Setup optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Setup scheduler
        if scheduler_type == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=3
            )
        else:
            self.scheduler = StepLR(self.optimizer, step_size=5, gamma=0.5)
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        self.best_val_acc = 0.0
        self.best_model_state = None
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Apply advanced augmentation if enabled
            if self.use_advanced_aug and np.random.random() < 0.5:
                images, labels_a, labels_b, lam = apply_augmentation_strategy(
                    images, labels, strategy=self.aug_strategy, alpha=self.aug_alpha
                )
            else:
                labels_a, labels_b, lam = labels, None, 1.0
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            
            # Compute loss
            if self.use_advanced_aug and labels_b is not None:
                loss = compute_augmented_loss(
                    self.criterion, outputs, labels_a, labels_b, lam, self.aug_strategy
                )
            else:
                loss = self.criterion(outputs, labels_a)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels_a.size(0)
            correct += (predicted == labels_a).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validate model"""
        results = evaluate_model(self.model, self.val_loader, self.device, self.criterion)
        val_loss = results['metrics'].get('loss', 0.0)
        val_acc = results['metrics']['accuracy'] * 100
        
        return val_loss, val_acc, results
    
    def train(self, num_epochs, early_stopping_patience=None, save_dir='results'):
        """
        Train model for multiple epochs
        
        Args:
            num_epochs (int): Number of epochs to train
            early_stopping_patience (int, optional): Early stopping patience
            save_dir (str): Directory to save checkpoints
        """
        os.makedirs(save_dir, exist_ok=True)
        
        patience_counter = 0
        
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Advanced Augmentation: {self.use_advanced_aug} ({self.aug_strategy if self.use_advanced_aug else 'none'})")
        print(f"Loss Function: {type(self.criterion).__name__}")
        print("-" * 60)
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc, val_results = self.validate()
            
            # Update learning rate
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Print epoch summary
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_state = self.model.state_dict().copy()
                
                # Save checkpoint
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'history': self.history
                }
                torch.save(checkpoint, os.path.join(save_dir, 'best_model.pth'))
                print(f"✓ Saved best model (Val Acc: {val_acc:.2f}%)")
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping
            if early_stopping_patience and patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print(f"\nLoaded best model (Val Acc: {self.best_val_acc:.2f}%)")
        
        return self.history
    
    def load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
        self.best_val_acc = checkpoint.get('val_acc', 0.0)
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

