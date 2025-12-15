"""
Evaluation metrics for pneumonia detection
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score
)


def calculate_metrics(y_true, y_pred, y_proba=None):
    """
    Calculate comprehensive classification metrics
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        y_proba (np.ndarray, optional): Predicted probabilities for positive class
        
    Returns:
        dict: Dictionary containing all metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    # Add per-class metrics
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    metrics['precision_per_class'] = precision_per_class.tolist()
    metrics['recall_per_class'] = recall_per_class.tolist()
    metrics['f1_per_class'] = f1_per_class.tolist()
    
    # Add confusion matrix
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
    
    # Add ROC-AUC if probabilities are provided
    if y_proba is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
            metrics['avg_precision'] = average_precision_score(y_true, y_proba)
        except ValueError:
            metrics['roc_auc'] = 0.0
            metrics['avg_precision'] = 0.0
    
    return metrics


def get_roc_curve(y_true, y_proba):
    """
    Calculate ROC curve data
    
    Args:
        y_true (np.ndarray): True labels
        y_proba (np.ndarray): Predicted probabilities for positive class
        
    Returns:
        tuple: (fpr, tpr, thresholds)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    return fpr, tpr, thresholds


def get_pr_curve(y_true, y_proba):
    """
    Calculate Precision-Recall curve data
    
    Args:
        y_true (np.ndarray): True labels
        y_proba (np.ndarray): Predicted probabilities for positive class
        
    Returns:
        tuple: (precision, recall, thresholds)
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    return precision, recall, thresholds


def evaluate_model(model, dataloader, device, criterion=None):
    """
    Evaluate model on a dataset
    
    Args:
        model (nn.Module): Trained model
        dataloader (DataLoader): Data loader for evaluation
        device (str): Device to run evaluation on
        criterion (nn.Module, optional): Loss function
        
    Returns:
        dict: Dictionary containing predictions, labels, metrics, and loss
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probas = []
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Calculate loss if criterion is provided
            if criterion is not None:
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                num_batches += 1
            
            # Get predictions
            _, preds = torch.max(outputs, 1)
            probas = torch.softmax(outputs, dim=1)[:, 1]  # Probability of positive class
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probas.extend(probas.cpu().numpy())
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probas = np.array(all_probas)
    
    # Calculate metrics
    metrics = calculate_metrics(all_labels, all_preds, all_probas)
    
    # Add average loss if calculated
    if criterion is not None and num_batches > 0:
        metrics['loss'] = total_loss / num_batches
    
    return {
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probas,
        'metrics': metrics
    }

