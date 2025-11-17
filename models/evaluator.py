"""
Evaluation and backtesting module for the stock prediction model.
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_model(model: nn.Module, test_data: dict, device: str = None,
                   batch_size: int = 64, threshold: float = 0.5):
    """
    Evaluate model on test data.
    
    Args:
        model: Trained LSTM model
        test_data: Dictionary with 'X_test' and 'y_test'
        device: Device to evaluate on
        batch_size: Batch size for evaluation
        threshold: Classification threshold
    
    Returns:
        Dictionary with evaluation metrics
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    model.eval()
    
    from torch.utils.data import DataLoader, TensorDataset
    
    test_dataset = TensorDataset(
        torch.FloatTensor(test_data['X_test']),
        torch.FloatTensor(test_data['y_test'])
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_X).squeeze()
            probabilities = outputs.cpu().numpy()
            predictions = (probabilities > threshold).astype(int)
            
            all_predictions.extend(predictions)
            all_targets.extend(batch_y.cpu().numpy())
            all_probabilities.extend(probabilities)
    
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_probabilities = np.array(all_probabilities)
    
    # Calculate metrics
    accuracy = accuracy_score(all_targets, all_predictions)
    precision = precision_score(all_targets, all_predictions, zero_division=0)
    recall = recall_score(all_targets, all_predictions, zero_division=0)
    f1 = f1_score(all_targets, all_predictions, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(all_targets, all_predictions)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'predictions': all_predictions,
        'targets': all_targets,
        'probabilities': all_probabilities
    }
    
    return metrics


def print_evaluation_results(metrics: dict):
    """
    Print evaluation results in a formatted way.
    
    Args:
        metrics: Dictionary with evaluation metrics
    """
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    print("\nConfusion Matrix:")
    print(metrics['confusion_matrix'])
    print("="*50)
    
    # Compare to baseline
    baseline_accuracy = 0.5  # Random guess
    improvement = metrics['accuracy'] - baseline_accuracy
    print(f"\nBaseline (Random): {baseline_accuracy*100:.2f}%")
    print(f"Improvement: {improvement*100:.2f} percentage points")
    print(f"Relative Improvement: {(improvement/baseline_accuracy)*100:.2f}%")
    print("="*50 + "\n")


def plot_confusion_matrix(metrics: dict, save_path: str = 'confusion_matrix.png'):
    """
    Plot confusion matrix.
    
    Args:
        metrics: Dictionary with evaluation metrics
        save_path: Path to save the plot
    """
    cm = metrics['confusion_matrix']
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f'Confusion matrix plot saved to {save_path}')
    plt.close()


def plot_prediction_distribution(metrics: dict, save_path: str = 'prediction_distribution.png'):
    """
    Plot distribution of predicted probabilities.
    
    Args:
        metrics: Dictionary with evaluation metrics
        save_path: Path to save the plot
    """
    probabilities = metrics['probabilities']
    targets = metrics['targets']
    
    plt.figure(figsize=(10, 6))
    plt.hist(probabilities[targets == 0], bins=50, alpha=0.5, label='Actual Down', color='red')
    plt.hist(probabilities[targets == 1], bins=50, alpha=0.5, label='Actual Up', color='green')
    plt.xlabel('Predicted Probability (Up)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Predicted Probabilities')
    plt.legend()
    plt.axvline(x=0.5, color='black', linestyle='--', label='Decision Threshold')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    print(f'Prediction distribution plot saved to {save_path}')
    plt.close()

