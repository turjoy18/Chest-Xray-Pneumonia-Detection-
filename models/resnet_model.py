"""
ResNet18 Model for Pneumonia Detection
Uses transfer learning with pretrained ImageNet weights
"""

import torch
import torch.nn as nn
import torchvision.models as models


class PneumoniaResNet18(nn.Module):
    """
    ResNet18 model adapted for binary classification (Normal vs Pneumonia)
    Uses transfer learning with pretrained ImageNet weights
    """
    
    def __init__(self, num_classes=2, pretrained=True, freeze_backbone=False):
        """
        Initialize ResNet18 model for pneumonia detection
        
        Args:
            num_classes (int): Number of output classes (2 for binary classification)
            pretrained (bool): Whether to use pretrained ImageNet weights
            freeze_backbone (bool): Whether to freeze the backbone layers
        """
        super(PneumoniaResNet18, self).__init__()
        
        # Load pretrained ResNet18
        self.backbone = models.resnet18(pretrained=pretrained)
        
        # Freeze backbone layers if specified
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Replace the final fully connected layer
        # ResNet18's fc layer expects 512 input features
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input images of shape (batch_size, 3, 224, 224)
            
        Returns:
            torch.Tensor: Logits of shape (batch_size, num_classes)
        """
        return self.backbone(x)
    
    def unfreeze_backbone(self):
        """Unfreeze all backbone layers for fine-tuning"""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def freeze_backbone(self):
        """Freeze all backbone layers except the final FC layer"""
        for param in self.backbone.parameters():
            param.requires_grad = False
        # Unfreeze the final FC layer
        for param in self.backbone.fc.parameters():
            param.requires_grad = True


def create_model(num_classes=2, pretrained=True, freeze_backbone=False, device='cuda'):
    """
    Factory function to create and initialize the model
    
    Args:
        num_classes (int): Number of output classes
        pretrained (bool): Whether to use pretrained weights
        freeze_backbone (bool): Whether to freeze backbone layers
        device (str): Device to move model to ('cuda' or 'cpu')
        
    Returns:
        PneumoniaResNet18: Initialized model
    """
    model = PneumoniaResNet18(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )
    model = model.to(device)
    return model

