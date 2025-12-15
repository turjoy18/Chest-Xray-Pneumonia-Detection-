"""
Data loading and preprocessing utilities for pneumonia detection
"""

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import numpy as np
from collections import Counter


def get_data_transforms(augment=True, image_size=224):
    """
    Get data transformation pipelines
    
    Args:
        augment (bool): Whether to apply data augmentation (for training)
        image_size (int): Target image size (default 224 for ResNet)
        
    Returns:
        transforms.Compose: Transformation pipeline
    """
    # ImageNet normalization stats (for pretrained models)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    if augment:
        # Training transforms with augmentation
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    else:
        # Validation/test transforms (no augmentation)
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    
    return transform


def create_dataloaders(data_dir, batch_size=32, image_size=224, 
                       use_weighted_sampler=False, num_workers=2):
    """
    Create data loaders for train, validation, and test sets
    
    Args:
        data_dir (str): Root directory containing 'train', 'val', 'test' folders
        batch_size (int): Batch size for data loaders
        image_size (int): Target image size
        use_weighted_sampler (bool): Whether to use weighted sampling for class imbalance
        num_workers (int): Number of worker processes for data loading
        
    Returns:
        tuple: (train_loader, val_loader, test_loader, class_names)
    """
    # Create datasets
    train_dataset = datasets.ImageFolder(
        root=f'{data_dir}/train',
        transform=get_data_transforms(augment=True, image_size=image_size)
    )
    
    val_dataset = datasets.ImageFolder(
        root=f'{data_dir}/val',
        transform=get_data_transforms(augment=False, image_size=image_size)
    )
    
    test_dataset = datasets.ImageFolder(
        root=f'{data_dir}/test',
        transform=get_data_transforms(augment=False, image_size=image_size)
    )
    
    # Get class names
    class_names = train_dataset.classes
    
    # Calculate class weights for weighted sampling if needed
    train_sampler = None
    if use_weighted_sampler:
        # Count samples per class
        train_targets = [label for _, label in train_dataset.samples]
        class_counts = Counter(train_targets)
        total_samples = len(train_targets)
        
        # Calculate weights (inverse frequency)
        class_weights = [
            total_samples / (len(class_counts) * class_counts[i])
            for i in range(len(class_counts))
        ]
        
        # Create weighted sampler
        sample_weights = [class_weights[label] for _, label in train_dataset.samples]
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, class_names


def get_class_distribution(dataloader, class_names):
    """
    Get class distribution from a data loader
    
    Args:
        dataloader (DataLoader): Data loader to analyze
        class_names (list): List of class names
        
    Returns:
        dict: Dictionary mapping class names to counts
    """
    class_counts = Counter()
    for _, labels in dataloader:
        for label in labels:
            class_counts[label.item()] += 1
    
    distribution = {class_names[i]: class_counts[i] for i in range(len(class_names))}
    return distribution

