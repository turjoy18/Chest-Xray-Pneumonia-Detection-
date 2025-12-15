"""
Grad-CAM (Gradient-weighted Class Activation Mapping) implementation
Creative Feature 1: Model interpretability visualization
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for visualizing model attention
    """
    
    def __init__(self, model, target_layer):
        """
        Initialize Grad-CAM
        
        Args:
            model (nn.Module): Trained model
            target_layer (nn.Module): Target layer to compute gradients for
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Save activation maps"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Save gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_image, class_idx=None):
        """
        Generate Class Activation Map
        
        Args:
            input_image (torch.Tensor): Input image tensor (1, C, H, W)
            class_idx (int, optional): Class index to generate CAM for. If None, uses predicted class.
            
        Returns:
            np.ndarray: Class activation map
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        
        # Get class index
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        output[0, class_idx].backward()
        
        # Get gradients and activations
        gradients = self.gradients[0]  # Shape: (C, H, W)
        activations = self.activations[0]  # Shape: (C, H, W)
        
        # Compute weights (global average pooling of gradients)
        weights = torch.mean(gradients, dim=(1, 2))  # Shape: (C,)
        
        # Generate CAM
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()
    
    def overlay_cam(self, image, cam, alpha=0.4):
        """
        Overlay CAM on original image
        
        Args:
            image (np.ndarray): Original image (H, W, 3) in range [0, 1]
            cam (np.ndarray): Class activation map (H, W)
            alpha (float): Transparency factor
            
        Returns:
            np.ndarray: Overlaid image
        """
        # Resize CAM to match image size
        if cam.shape != image.shape[:2]:
            cam = cv2.resize(cam, (image.shape[1], image.shape[0]))
        
        # Convert CAM to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = np.float32(heatmap) / 255
        
        # Convert grayscale image to RGB if needed
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)
        
        # Overlay
        overlayed = (1 - alpha) * image + alpha * heatmap
        overlayed = np.clip(overlayed, 0, 1)
        
        return overlayed


def visualize_gradcam(model, dataloader, class_names, device, num_samples=4, 
                      target_layer_name='layer4', save_path=None):
    """
    Visualize Grad-CAM for sample predictions
    
    Args:
        model (nn.Module): Trained model
        dataloader (DataLoader): Data loader
        class_names (list): List of class names
        device (str): Device to run inference on
        num_samples (int): Number of samples to visualize
        target_layer_name (str): Name of target layer for Grad-CAM
        save_path (str, optional): Path to save the figure
    """
    # Get target layer
    if hasattr(model, 'backbone'):
        # For our ResNet18 wrapper
        target_layer = None
        for name, module in model.backbone.named_modules():
            if name == target_layer_name:
                target_layer = module
                break
        if target_layer is None:
            # Default to last conv layer
            target_layer = model.backbone.layer4[-1].conv2
    else:
        # For standard ResNet
        target_layer = model.layer4[-1].conv2
    
    gradcam = GradCAM(model, target_layer)
    
    # Get a batch
    images, labels = next(iter(dataloader))
    images = images.to(device)
    
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        probas = torch.softmax(outputs, dim=1)
    
    # Denormalize for display
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    
    num_samples = min(num_samples, len(images))
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_samples):
        # Original image
        img = images[idx:idx+1]
        img_display = img[0].cpu() * std.cpu() + mean.cpu()
        img_display = torch.clamp(img_display, 0, 1)
        img_display = img_display.permute(1, 2, 0).numpy()
        if img_display.shape[2] == 3:
            img_display = np.mean(img_display, axis=2)  # Convert to grayscale for display
        
        # Generate CAM
        cam = gradcam.generate_cam(img, class_idx=preds[idx].item())
        
        # Overlay
        overlayed = gradcam.overlay_cam(img_display, cam)
        
        true_label = class_names[labels[idx].item()]
        pred_label = class_names[preds[idx].item()]
        confidence = probas[idx][preds[idx]].item()
        color = 'green' if labels[idx] == preds[idx] else 'red'
        
        # Plot original
        axes[idx, 0].imshow(img_display, cmap='gray')
        axes[idx, 0].set_title(f'Original\nTrue: {true_label}', fontsize=10)
        axes[idx, 0].axis('off')
        
        # Plot CAM
        axes[idx, 1].imshow(cam, cmap='jet')
        axes[idx, 1].set_title('Grad-CAM Heatmap', fontsize=10)
        axes[idx, 1].axis('off')
        
        # Plot overlay
        axes[idx, 2].imshow(overlayed)
        axes[idx, 2].set_title(f'Overlay\nPred: {pred_label} ({confidence:.2f})',
                              color=color, fontsize=10, fontweight='bold')
        axes[idx, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Grad-CAM visualizations saved to {save_path}")
    
    plt.show()

