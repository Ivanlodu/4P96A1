"""
Visualization utilities for plotting training results and analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11


def plot_training_history(history, title="Training History", save_path=None):
    """
    Plot training and validation loss/accuracy curves
    
    Args:
        history: Dictionary with 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        title: Plot title
        save_path: Path to save figure (optional)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plot loss
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot accuracy
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curves')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_learning_rate_schedule(history, title="Learning Rate Schedule", save_path=None):
    """
    Plot learning rate over epochs
    
    Args:
        history: Dictionary with 'lr' key
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    epochs = range(1, len(history['lr']) + 1)
    ax.plot(epochs, history['lr'], 'g-', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_ablation_study(results_df, save_path=None):
    """
    Plot ablation study results
    
    Args:
        results_df: DataFrame with columns ['Configuration', 'Test Accuracy', 'Improvement']
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = range(len(results_df))
    
    # Plot bars
    bars = ax.bar(x, results_df['Test Accuracy'], color='steelblue', alpha=0.8)
    
    # Add value labels on bars
    for i, (idx, row) in enumerate(results_df.iterrows()):
        ax.text(i, row['Test Accuracy'] + 0.5, 
               f"{row['Test Accuracy']:.2f}%", 
               ha='center', va='bottom', fontweight='bold')
        
        if i > 0:  # Skip baseline
            improvement = row['Improvement']
            color = 'green' if improvement > 0 else 'red'
            ax.text(i, row['Test Accuracy'] - 2, 
                   f"+{improvement:.2f}%" if improvement > 0 else f"{improvement:.2f}%",
                   ha='center', va='top', color=color, fontweight='bold')
    
    ax.set_xlabel('Configuration')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Ablation Study: Component Contribution Analysis', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(results_df['Configuration'], rotation=45, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_labeled_data_scaling(results, save_path=None):
    """
    Plot test accuracy vs. percentage of labeled data
    
    Args:
        results: Dictionary {labeled_percentage: (mean_acc, std_acc)}
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    percentages = sorted(results.keys())
    means = [results[p][0] for p in percentages]
    stds = [results[p][1] for p in percentages]
    
    # Plot with error bars
    ax.errorbar(percentages, means, yerr=stds, marker='o', markersize=8,
               linewidth=2, capsize=5, capthick=2, label='Semi-Supervised')
    
    ax.set_xlabel('Percentage of Labeled Data (%)')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Test Accuracy vs. Amount of Labeled Data', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_regularization_comparison(results_dict, save_path=None):
    """
    Compare different regularization techniques
    
    Args:
        results_dict: Dictionary {technique_name: {param: accuracy}}
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, len(results_dict), figsize=(6*len(results_dict), 5))
    
    if len(results_dict) == 1:
        axes = [axes]
    
    for idx, (technique, results) in enumerate(results_dict.items()):
        ax = axes[idx]
        
        params = list(results.keys())
        accuracies = list(results.values())
        
        ax.plot(range(len(params)), accuracies, marker='o', 
               markersize=10, linewidth=2, color='steelblue')
        
        # Find best
        best_idx = np.argmax(accuracies)
        ax.scatter([best_idx], [accuracies[best_idx]], 
                  color='red', s=200, zorder=5, marker='*', 
                  label=f'Best: {accuracies[best_idx]:.2f}%')
        
        ax.set_xlabel('Hyperparameter Value')
        ax.set_ylabel('Test Accuracy (%)')
        ax.set_title(f'{technique}', fontweight='bold')
        ax.set_xticks(range(len(params)))
        ax.set_xticklabels(params, rotation=45)
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.suptitle('Regularization Technique Comparison', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_confusion_matrix(cm, class_names, save_path=None):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix (numpy array)
        class_names: List of class names
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
               xticklabels=class_names, yticklabels=class_names,
               cbar_kws={'label': 'Proportion'}, ax=ax)
    
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_weight_magnitude_distribution(model, save_path=None):
    """
    Plot distribution of weight magnitudes
    
    Args:
        model: Neural network model
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Collect all weights
    all_weights = []
    for param in model.parameters():
        all_weights.extend(param.data.cpu().numpy().flatten())
    
    all_weights = np.array(all_weights)
    
    # Histogram
    ax1.hist(all_weights, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Weight Value')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Weight Distribution')
    ax1.grid(True, alpha=0.3)
    
    # Magnitude histogram
    magnitudes = np.abs(all_weights)
    ax2.hist(magnitudes, bins=50, color='coral', alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Weight Magnitude')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Weight Magnitude Distribution')
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Weight Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_results_table(results_list, save_path=None):
    """
    Create and display results table
    
    Args:
        results_list: List of dictionaries with results
        save_path: Path to save table as CSV
    
    Returns:
        DataFrame with results
    """
    df = pd.DataFrame(results_list)
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Saved results table to {save_path}")
    
    # Display nicely formatted table
    print("\n" + "=" * 80)
    print(df.to_string(index=False))
    print("=" * 80 + "\n")
    
    return df


def plot_multiple_runs(histories, labels, save_path=None):
    """
    Plot multiple training runs for comparison
    
    Args:
        histories: List of history dictionaries
        labels: List of labels for each run
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))
    
    for i, (history, label) in enumerate(zip(histories, labels)):
        epochs = range(1, len(history['val_loss']) + 1)
        
        # Plot validation loss
        ax1.plot(epochs, history['val_loss'], color=colors[i], 
                label=label, linewidth=2, alpha=0.8)
        
        # Plot validation accuracy
        ax2.plot(epochs, history['val_acc'], color=colors[i],
                label=label, linewidth=2, alpha=0.8)
    
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Validation Loss')
    ax1.set_title('Validation Loss Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation Accuracy (%)')
    ax2.set_title('Validation Accuracy Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Multiple Runs Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()