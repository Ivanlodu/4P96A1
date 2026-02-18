"""
Stage 4: Semi-Supervised Learning

This script implements Method C: Consistency Regularization with Data Augmentation

The method uses:
1. Supervised loss on labeled data
2. Consistency loss on unlabeled data (predictions should be consistent across augmentations)
3. Warm-up schedule for consistency weight

Experiments run with multiple random seeds for statistical robustness.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path

from config import *
from utils.data_utils import load_fashion_mnist, create_data_loaders
from utils.model_utils import create_model
from utils.training_utils import Trainer, EarlyStopping
from utils.visualization import plot_training_history, plot_multiple_runs


def consistency_loss(outputs1, outputs2):
    """
    Compute consistency loss between two predictions
    
    Args:
        outputs1: Model predictions on augmented view 1 (logits)
        outputs2: Model predictions on augmented view 2 (logits)
    
    Returns:
        MSE loss between the probability distributions
    """
    probs1 = F.softmax(outputs1, dim=1)
    probs2 = F.softmax(outputs2, dim=1)
    return F.mse_loss(probs1, probs2)


def get_consistency_weight(epoch, warmup_epochs, max_weight=1.0):
    """
    Get consistency weight with sigmoid warmup schedule
    
    Args:
        epoch: Current epoch
        warmup_epochs: Number of warmup epochs
        max_weight: Maximum weight value
    
    Returns:
        Consistency weight for current epoch
    """
    if epoch >= warmup_epochs:
        return max_weight
    
    phase = epoch / warmup_epochs
    return max_weight * np.exp(-5.0 * (1.0 - phase) ** 2)


class ConsistencyDataset(torch.utils.data.Dataset):
    """
    Dataset wrapper that applies augmentation twice to create two different views
    for consistency regularization
    """
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        
        if self.transform is not None:
            img1 = self.transform(img)
            img2 = self.transform(img)
        else:
            img1 = img
            img2 = img
        
        return img1, img2, label


class SemiSupervisedTrainer:
    """
    Trainer for semi-supervised learning with consistency regularization
    """
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.history = {
            'train_loss': [],
            'supervised_loss': [],
            'consistency_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'consistency_weight': []
        }
    
    def train_epoch(self, labeled_loader, unlabeled_loader, optimizer, criterion,
                   consistency_lambda):
        """
        Train for one epoch with semi-supervised learning
        
        Args:
            labeled_loader: Loader for labeled data
            unlabeled_loader: Loader for unlabeled data (returns two augmented views)
            optimizer: Optimizer
            criterion: Loss function (CrossEntropyLoss)
            consistency_lambda: Weight for consistency loss
        
        Returns:
            Losses and accuracy
        """
        self.model.train()
        
        total_supervised_loss = 0
        total_consistency_loss = 0
        total_loss = 0
        correct = 0
        total_labeled = 0
        
        labeled_iter = iter(labeled_loader)
        unlabeled_iter = iter(unlabeled_loader)
        n_batches = max(len(labeled_loader), len(unlabeled_loader))
        
        for batch_idx in range(n_batches):
            optimizer.zero_grad()
            
            # Supervised loss on labeled data
            try:
                labeled_data, labeled_targets = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(labeled_loader)
                labeled_data, labeled_targets = next(labeled_iter)
            
            labeled_data = labeled_data.to(self.device).view(labeled_data.size(0), -1)
            labeled_targets = labeled_targets.to(self.device)
            
            labeled_outputs = self.model(labeled_data)
            supervised_loss = criterion(labeled_outputs, labeled_targets)
            
            # Consistency loss on unlabeled data
            if consistency_lambda > 0:
                try:
                    unlabeled_view1, unlabeled_view2, _ = next(unlabeled_iter)
                except StopIteration:
                    unlabeled_iter = iter(unlabeled_loader)
                    unlabeled_view1, unlabeled_view2, _ = next(unlabeled_iter)
                
                unlabeled_view1 = unlabeled_view1.to(self.device).view(unlabeled_view1.size(0), -1)
                unlabeled_view2 = unlabeled_view2.to(self.device).view(unlabeled_view2.size(0), -1)
                
                with torch.no_grad():
                    outputs_view1 = self.model(unlabeled_view1)
                
                outputs_view2 = self.model(unlabeled_view2)
                cons_loss = consistency_loss(outputs_view2, outputs_view1)
                
                loss = supervised_loss + consistency_lambda * cons_loss
                total_consistency_loss += cons_loss.item()
            else:
                loss = supervised_loss
            
            loss.backward()
            optimizer.step()
            
            total_supervised_loss += supervised_loss.item()
            total_loss += loss.item()
            
            pred = labeled_outputs.argmax(dim=1, keepdim=True)
            correct += pred.eq(labeled_targets.view_as(pred)).sum().item()
            total_labeled += labeled_targets.size(0)
        
        return (total_loss / n_batches, 
                total_supervised_loss / n_batches,
                total_consistency_loss / n_batches,
                100. * correct / total_labeled)
    
    def evaluate(self, data_loader, criterion):
        """Evaluate model on given dataset"""
        self.model.eval()
        
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in data_loader:
                data = data.to(self.device).view(data.size(0), -1)
                target = target.to(self.device)
                
                output = self.model(data)
                loss = criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        return total_loss / len(data_loader), 100. * correct / total
    
    def train(self, labeled_loader, unlabeled_loader, val_loader, epochs,
             learning_rate, momentum, consistency_lambda_max, warmup_epochs,
             early_stopping=None, verbose=True):
        """
        Complete semi-supervised training loop
        """
        import torch.optim as optim
        
        optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=momentum)
        criterion = nn.CrossEntropyLoss()
        
        if verbose:
            print(f"\nTraining semi-supervised model for {epochs} epochs")
            print(f"Batch size: {labeled_loader.batch_size}")
            print(f"Consistency warmup: {warmup_epochs} epochs")
            print(f"Maximum consistency weight: {consistency_lambda_max}\n")
        
        for epoch in range(epochs):
            consistency_lambda = get_consistency_weight(
                epoch, warmup_epochs, consistency_lambda_max
            )
            
            train_loss, sup_loss, cons_loss, train_acc = self.train_epoch(
                labeled_loader, unlabeled_loader, optimizer, criterion, consistency_lambda
            )
            
            val_loss, val_acc = self.evaluate(val_loader, criterion)
            
            self.history['train_loss'].append(train_loss)
            self.history['supervised_loss'].append(sup_loss)
            self.history['consistency_loss'].append(cons_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['consistency_weight'].append(consistency_lambda)
            
            if verbose and (epoch + 1) % 5 == 0:
                print(f'Epoch {epoch+1}/{epochs} - '
                      f'Loss: {train_loss:.4f} (Sup: {sup_loss:.4f}, Cons: {cons_loss:.4f}), '
                      f'Train: {train_acc:.2f}%, Val: {val_acc:.2f}%, λ: {consistency_lambda:.4f}')
            
            if early_stopping is not None and early_stopping(val_loss):
                if verbose:
                    print(f'\nEarly stopping triggered at epoch {epoch+1}')
                break
        
        return self.history


def create_consistency_loaders(full_dataset, split_indices, batch_size, 
                               preprocessing_method, augmentation_config):
    """
    Create data loaders with consistency augmentation for unlabeled data
    
    Returns loaders where unlabeled loader returns two augmented views
    """
    standard_loaders = create_data_loaders(
        full_dataset, split_indices, batch_size,
        preprocessing_method, augmentation_config
    )
    
    unlabeled_indices = split_indices['unlabeled']
    unlabeled_subset = torch.utils.data.Subset(full_dataset, unlabeled_indices)
    
    # Define augmentation transform (noise injection)
    class AddGaussianNoise:
        """Add Gaussian noise for data augmentation"""
        def __init__(self, std=0.05):
            self.std = std
        
        def __call__(self, tensor):
            return tensor + torch.randn_like(tensor) * self.std
    
    augmentation_transform = AddGaussianNoise(std=0.05)
    consistency_dataset = ConsistencyDataset(unlabeled_subset, augmentation_transform)
    
    unlabeled_loader = torch.utils.data.DataLoader(
        consistency_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    return {
        'labeled': standard_loaders['labeled'],
        'unlabeled': unlabeled_loader,
        'val': standard_loaders['val'],
        'test': standard_loaders['test']
    }


def run_semi_supervised_experiment(loaders, seed, config, epochs, batch_size, 
                                   consistency_lambda, warmup_epochs):
    """
    Run semi-supervised learning experiment with a given seed
    
    Args:
        loaders: Dictionary of data loaders
        seed: Random seed for reproducibility
        config: Network configuration
        epochs: Number of training epochs
        batch_size: Batch size
        consistency_lambda: Maximum consistency weight
        warmup_epochs: Number of warmup epochs
    
    Returns:
        Results dictionary
    """
    print(f"\n{'='*60}")
    print(f"Running semi-supervised experiment with seed: {seed}")
    print(f"{'='*60}")
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create model with dropout (use best configuration from Stage 3)
    model = create_model(config, dropout_rate=0.25)
    trainer = SemiSupervisedTrainer(model)
    
    # Setup early stopping
    early_stopping = EarlyStopping(patience=5)
    
    # Train with semi-supervised learning
    history = trainer.train(
        labeled_loader=loaders['labeled'],
        unlabeled_loader=loaders['unlabeled'],
        val_loader=loaders['val'],
        epochs=epochs,
        learning_rate=TRAINING_CONFIG['learning_rate'],
        momentum=TRAINING_CONFIG['momentum'],
        consistency_lambda_max=consistency_lambda,
        warmup_epochs=warmup_epochs,
        early_stopping=early_stopping,
        verbose=True
    )
    
    # Evaluate on test set
    print(f"\n{'='*60}")
    print("Evaluating on test set...")
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = trainer.evaluate(loaders['test'], criterion)
    
    print(f"\nTest Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Accuracy: {test_acc:.2f}%")
    print(f"  Epochs completed: {len(history['train_loss'])}")
    
    return {
        'seed': seed,
        'test_loss': test_loss,
        'test_acc': test_acc,
        'history': history,
        'model': model
    }


def main():
    """Main function for Stage 4"""
    
    print("=" * 60)
    print("STAGE 4: Semi-Supervised Learning")
    print("Method: Consistency Regularization with Data Augmentation")
    print("=" * 60)
    
    # Configuration parameters (optimized for computational efficiency)
    STAGE4_EPOCHS = 40
    STAGE4_BATCH_SIZE = 128
    STAGE4_WARMUP = 5
    STAGE4_LAMBDA = 1.0
    
    # Load split indices
    split_path = Path(PATHS['data_dir']) / 'split_indices.pt'
    if not split_path.exists():
        print("Error: Run previous stages first.")
        return
    
    split_indices = torch.load(split_path, weights_only=False)
    
    # Load dataset
    print("\nLoading Fashion-MNIST dataset...")
    train_dataset, test_dataset = load_fashion_mnist(PATHS['data_dir'])
    full_dataset = torch.utils.data.ConcatDataset([train_dataset, test_dataset])
    
    # Create data loaders with consistency augmentation
    print("Creating data loaders...")
    loaders = create_consistency_loaders(
        full_dataset,
        split_indices,
        STAGE4_BATCH_SIZE,
        PREPROCESSING_CONFIG['method1'],
        AUGMENTATION_CONFIG
    )
    
    print(f"\nData loader information:")
    print(f"  Labeled batches: {len(loaders['labeled'])}")
    print(f"  Unlabeled batches: {len(loaders['unlabeled'])}")
    print(f"  Validation batches: {len(loaders['val'])}")
    print(f"  Test batches: {len(loaders['test'])}")
    
    # Run experiments with 2 seeds for statistical robustness
    print("\n" + "=" * 60)
    print("Running Semi-Supervised Experiments")
    print("=" * 60)
    
    # Use first 2 seeds: 1 and 123
    experiment_seeds = [RANDOM_SEEDS[0], RANDOM_SEEDS[1]]
    all_results = []
    all_histories = []
    
    for seed in experiment_seeds:
        result = run_semi_supervised_experiment(
            loaders, seed, NETWORK_CONFIG,
            STAGE4_EPOCHS, STAGE4_BATCH_SIZE,
            STAGE4_LAMBDA, STAGE4_WARMUP
        )
        all_results.append(result)
        all_histories.append(result['history'])
    
    # Aggregate results
    print("\n" + "=" * 60)
    print("Aggregated Semi-Supervised Results")
    print("=" * 60)
    
    test_accs = [r['test_acc'] for r in all_results]
    test_losses = [r['test_loss'] for r in all_results]
    
    print(f"\nTest Accuracy:")
    print(f"  Mean: {np.mean(test_accs):.2f}%")
    print(f"  Std:  {np.std(test_accs):.2f}%")
    print(f"  Min:  {np.min(test_accs):.2f}%")
    print(f"  Max:  {np.max(test_accs):.2f}%")
    
    # Load baseline for comparison
    baseline_path = Path(PATHS['results_dir']) / 'stage2_summary.pt'
    baseline = torch.load(baseline_path, weights_only=False)
    baseline_acc = baseline['mean_accuracy']
    
    improvement = np.mean(test_accs) - baseline_acc
    
    print(f"\n{'='*60}")
    print("Comparison with Baseline")
    print(f"{'='*60}")
    print(f"  Baseline (10% labeled): {baseline_acc:.2f}%")
    print(f"  Semi-supervised (10% labeled + 80% unlabeled): {np.mean(test_accs):.2f}% ± {np.std(test_accs):.2f}%")
    print(f"  Improvement: {improvement:+.2f}%")
    
    # Save results
    import pandas as pd
    
    results_data = []
    for result in all_results:
        results_data.append({
            'Stage': 'Stage 4 - Semi-Supervised',
            'Seed': result['seed'],
            'Test Accuracy': result['test_acc'],
            'Test Loss': result['test_loss'],
            'Method': 'Consistency Regularization',
            'Epochs': len(result['history']['train_loss'])
        })
    
    df = pd.DataFrame(results_data)
    csv_path = Path(PATHS['results_dir']) / 'stage4_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nSaved results to {csv_path}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # Individual training histories
    for i, (result, seed) in enumerate(zip(all_results, experiment_seeds)):
        plot_training_history(
            result['history'],
            title=f"Semi-Supervised Training (Seed: {seed})",
            save_path=Path(PATHS['figures_dir']) / f'stage4_history_seed{seed}.png'
        )
    
    # Plot all runs together
    plot_multiple_runs(
        all_histories,
        labels=[f'Seed {s}' for s in experiment_seeds],
        save_path=Path(PATHS['figures_dir']) / 'stage4_all_runs.png'
    )
    
    # Consistency analysis plots
    import matplotlib.pyplot as plt
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(all_histories[0]['consistency_weight']) + 1)
    
    # Consistency weight rampup
    ax1.plot(epochs, all_histories[0]['consistency_weight'], 
             linewidth=2, color='purple')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Consistency Weight (λ)', fontsize=12)
    ax1.set_title('Consistency Weight Rampup Schedule', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # Consistency loss over time (both seeds)
    for i, history in enumerate(all_histories):
        ax2.plot(epochs[:len(history['consistency_loss'])], 
                history['consistency_loss'], 
                label=f'Seed {experiment_seeds[i]}',
                linewidth=2, alpha=0.7)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Consistency Loss', fontsize=12)
    ax2.set_title('Consistency Loss Over Training', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(Path(PATHS['figures_dir']) / 'stage4_consistency_analysis.png', dpi=300)
    plt.close()
    
    print(f"Saved figures to {PATHS['figures_dir']}")
    
    # Save summary for Stage 5 analysis
    summary = {
        'mean_accuracy': np.mean(test_accs),
        'std_accuracy': np.std(test_accs),
        'mean_loss': np.mean(test_losses),
        'improvement_over_baseline': improvement,
        'seeds_used': experiment_seeds,
        'epochs_trained': STAGE4_EPOCHS,
        'consistency_lambda': STAGE4_LAMBDA,
        'warmup_epochs': STAGE4_WARMUP,
        'all_results': all_results
    }
    
    summary_path = Path(PATHS['results_dir']) / 'stage4_summary.pt'
    torch.save(summary, summary_path)
    print(f"Saved summary to {summary_path}")
    
    print("\n" + "=" * 60)
    print("STAGE 4 COMPLETED")
    print("=" * 60)
    print(f"\nSemi-Supervised Performance: {np.mean(test_accs):.2f}% ± {np.std(test_accs):.2f}%")
    print(f"Improvement over baseline: {improvement:+.2f}%")
    print(f"\nSeeds used: {experiment_seeds}")
    print("\nNext step: Run stage5_analysis.py for comprehensive analysis")


if __name__ == "__main__":
    main()