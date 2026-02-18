"""
Stage 3: Architecture Selection and Regularization

This script implements and compares:
1. L2 Regularization (Weight Decay)
2. Dropout Regularization
3. Network Pruning
4. Adaptive Learning Rate Scheduling
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path

from config import *
from utils.data_utils import load_fashion_mnist, create_data_loaders
from utils.model_utils import create_model, PrunedFeedForwardNN
from utils.training_utils import Trainer, EarlyStopping, LearningRateScheduler
from utils.visualization import (
    plot_training_history, plot_regularization_comparison,
    create_results_table
)


def train_with_l2_regularization(train_loader, val_loader, test_loader, lambda_values):
    """
    Technique 1: L2 Regularization (Weight Decay)
    
    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        lambda_values: List of lambda values to try
    
    Returns:
        Dictionary with results for each lambda
    """
    print("\n" + "=" * 60)
    print("TECHNIQUE 1: L2 Regularization (Weight Decay)")
    print("=" * 60)
    
    results = {}
    
    for lambda_val in lambda_values:
        print(f"\nTraining with lambda = {lambda_val}")
        
        # Use first seed for this experiment
        torch.manual_seed(RANDOM_SEEDS[0])
        np.random.seed(RANDOM_SEEDS[0])
        
        # Create model
        model = create_model(NETWORK_CONFIG)
        trainer = Trainer(model)
        
        # Setup early stopping
        early_stopping = EarlyStopping(patience=TRAINING_CONFIG['patience'])
        
        # Train with L2 regularization
        history, training_time = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=TRAINING_CONFIG['epochs'],
            learning_rate=TRAINING_CONFIG['learning_rate'],
            momentum=TRAINING_CONFIG['momentum'],
            l2_lambda=lambda_val,
            early_stopping=early_stopping,
            verbose=True  # Changed to True to see progress
        )
        
        # Evaluate
        import torch.nn as nn
        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc = trainer.evaluate(test_loader, criterion)
        
        # Get weight magnitudes
        weight_stats = model.get_weight_magnitudes()
        
        print(f"  Test Accuracy: {test_acc:.2f}%")
        print(f"  Weight magnitude mean: {weight_stats['mean']:.6f}")
        
        results[lambda_val] = {
            'test_acc': test_acc,
            'test_loss': test_loss,
            'weight_mean': weight_stats['mean'],
            'history': history
        }
    
    return results


def train_with_dropout(train_loader, val_loader, test_loader, dropout_rates):
    """
    Technique 2: Dropout Regularization
    
    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        dropout_rates: List of dropout rates to try
    
    Returns:
        Dictionary with results for each dropout rate
    """
    print("\n" + "=" * 60)
    print("TECHNIQUE 2: Dropout Regularization")
    print("=" * 60)
    
    results = {}
    
    for dropout_rate in dropout_rates:
        print(f"\nTraining with dropout rate = {dropout_rate}")
        
        # Use first seed
        torch.manual_seed(RANDOM_SEEDS[0])
        np.random.seed(RANDOM_SEEDS[0])
        
        # Create model with dropout
        model = create_model(NETWORK_CONFIG, dropout_rate=dropout_rate)
        trainer = Trainer(model)
        
        # Setup early stopping
        early_stopping = EarlyStopping(patience=TRAINING_CONFIG['patience'])
        
        # Train
        history, training_time = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=TRAINING_CONFIG['epochs'],
            learning_rate=TRAINING_CONFIG['learning_rate'],
            momentum=TRAINING_CONFIG['momentum'],
            early_stopping=early_stopping,
            verbose=True  # Changed to True to see progress
        )
        
        # Evaluate
        import torch.nn as nn
        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc = trainer.evaluate(test_loader, criterion)
        
        print(f"  Test Accuracy: {test_acc:.2f}%")
        
        results[dropout_rate] = {
            'test_acc': test_acc,
            'test_loss': test_loss,
            'history': history
        }
    
    return results


def train_with_pruning(train_loader, val_loader, test_loader, pruning_rates):
    """
    Technique 3: Network Pruning
    
    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        pruning_rates: List of pruning rates to try
    
    Returns:
        Dictionary with results for each pruning rate
    """
    print("\n" + "=" * 60)
    print("TECHNIQUE 3: Network Pruning")
    print("=" * 60)
    
    results = {}
    
    for pruning_rate in pruning_rates:
        print(f"\nTraining with pruning rate = {pruning_rate}")
        
        # Use first seed
        torch.manual_seed(RANDOM_SEEDS[0])
        np.random.seed(RANDOM_SEEDS[0])
        
        # Create larger network (2x hidden units)
        larger_config = NETWORK_CONFIG.copy()
        larger_config['hidden_layers'] = [h * 2 for h in NETWORK_CONFIG['hidden_layers']]
        
        # Create model with pruning capability
        model = create_model(larger_config, pruning=True)
        print(f"  Initial parameters: {model.get_num_parameters():,}")
        
        trainer = Trainer(model)
        
        # Initial training
        print("  Phase 1: Training full network...")
        early_stopping = EarlyStopping(patience=TRAINING_CONFIG['patience'])
        
        history1, _ = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=TRAINING_CONFIG['epochs'],
            learning_rate=TRAINING_CONFIG['learning_rate'],
            momentum=TRAINING_CONFIG['momentum'],
            early_stopping=early_stopping,
            verbose=False
        )
        
        # Prune
        print(f"  Phase 2: Pruning {pruning_rate*100:.0f}% of weights...")
        model.prune_weights(pruning_rate)
        
        # Fine-tune
        print("  Phase 3: Fine-tuning pruned network...")
        early_stopping = EarlyStopping(patience=TRAINING_CONFIG['patience'] // 2)
        
        history2, _ = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=TRAINING_CONFIG['epochs'] // 2,
            learning_rate=TRAINING_CONFIG['learning_rate'] * 0.1,
            momentum=TRAINING_CONFIG['momentum'],
            early_stopping=early_stopping,
            verbose=False
        )
        
        # Evaluate
        import torch.nn as nn
        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc = trainer.evaluate(test_loader, criterion)
        
        print(f"  Test Accuracy after pruning: {test_acc:.2f}%")
        
        # Combine histories
        history = {
            'train_loss': history1['train_loss'] + history2['train_loss'],
            'train_acc': history1['train_acc'] + history2['train_acc'],
            'val_loss': history1['val_loss'] + history2['val_loss'],
            'val_acc': history1['val_acc'] + history2['val_acc'],
            'lr': history1['lr'] + history2['lr']
        }
        
        results[pruning_rate] = {
            'test_acc': test_acc,
            'test_loss': test_loss,
            'history': history
        }
    
    return results


def train_with_lr_scheduling(train_loader, val_loader, test_loader, schedule_configs):
    """
    Technique 4: Adaptive Learning Rate Scheduling
    
    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        schedule_configs: List of scheduling configurations
    
    Returns:
        Dictionary with results for each configuration
    """
    print("\n" + "=" * 60)
    print("TECHNIQUE 4: Adaptive Learning Rate Scheduling")
    print("=" * 60)
    
    results = {}
    
    for config_name, schedule_type in schedule_configs:
        print(f"\nTraining with {config_name}...")
        
        # Use first seed
        torch.manual_seed(RANDOM_SEEDS[0])
        np.random.seed(RANDOM_SEEDS[0])
        
        # Create model
        model = create_model(NETWORK_CONFIG)
        trainer = Trainer(model)
        
        # Setup optimizer
        import torch.optim as optim
        optimizer = optim.SGD(
            model.parameters(),
            lr=TRAINING_CONFIG['learning_rate'],
            momentum=TRAINING_CONFIG['momentum']
        )
        
        # Setup learning rate scheduler
        lr_scheduler = LearningRateScheduler(
            optimizer,
            schedule_type=schedule_type,
            decay_factor=REGULARIZATION_CONFIG['lr_decay_factor'],
            decay_epochs=REGULARIZATION_CONFIG['lr_decay_epochs'],
            gamma=REGULARIZATION_CONFIG['lr_gamma']
        )
        
        # Setup early stopping
        early_stopping = EarlyStopping(patience=TRAINING_CONFIG['patience'])
        
        # Train
        history, training_time = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=TRAINING_CONFIG['epochs'],
            learning_rate=TRAINING_CONFIG['learning_rate'],
            momentum=TRAINING_CONFIG['momentum'],
            early_stopping=early_stopping,
            lr_scheduler=lr_scheduler,
            verbose=False
        )
        
        # Evaluate
        import torch.nn as nn
        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc = trainer.evaluate(test_loader, criterion)
        
        print(f"  Test Accuracy: {test_acc:.2f}%")
        
        results[config_name] = {
            'test_acc': test_acc,
            'test_loss': test_loss,
            'history': history
        }
    
    return results


def main():
    """Main function for Stage 3"""
    
    print("=" * 60)
    print("STAGE 3: Architecture Selection and Regularization")
    print("=" * 60)
    
    # Load split indices and dataset
    split_path = Path(PATHS['data_dir']) / 'split_indices.pt'
    if not split_path.exists():
        print("Error: Run stage1 and stage2 first.")
        return
    
    split_indices = torch.load(split_path, weights_only=False)
    
    print("\nLoading Fashion-MNIST dataset...")
    train_dataset, test_dataset = load_fashion_mnist(PATHS['data_dir'])
    full_dataset = torch.utils.data.ConcatDataset([train_dataset, test_dataset])
    
    # Create data loaders
    print("Creating data loaders...")
    loaders = create_data_loaders(
        full_dataset,
        split_indices,
        batch_size=TRAINING_CONFIG['batch_size'],
        preprocessing_method=PREPROCESSING_CONFIG['method1'],
        augmentation_config=AUGMENTATION_CONFIG
    )
    
    # Load baseline results
    baseline_path = Path(PATHS['results_dir']) / 'stage2_summary.pt'
    baseline = torch.load(baseline_path, weights_only=False)
    baseline_acc = baseline['mean_accuracy']
    
    print(f"\nBaseline accuracy: {baseline_acc:.2f}%")
    
    # Dictionary to store all results
    all_technique_results = {}
    
    # TECHNIQUE 1: L2 Regularization
    l2_results = train_with_l2_regularization(
        loaders['labeled'],
        loaders['val'],
        loaders['test'],
        REGULARIZATION_CONFIG['l2_lambda']
    )
    all_technique_results['L2 Regularization'] = {
        k: v['test_acc'] for k, v in l2_results.items()
    }
    
    # TECHNIQUE 2: Dropout
    dropout_results = train_with_dropout(
        loaders['labeled'],
        loaders['val'],
        loaders['test'],
        REGULARIZATION_CONFIG['dropout_rates']
    )
    all_technique_results['Dropout'] = {
        k: v['test_acc'] for k, v in dropout_results.items()
    }
    
    print("\nGenerating comparison plots...")
    plot_regularization_comparison(
        all_technique_results,
        save_path=Path(PATHS['figures_dir']) / 'stage3_regularization_comparison.png'
    )
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary of Regularization Techniques")
    print("=" * 60)
    
    summary_data = []
    
    for technique, results in all_technique_results.items():
        best_param = max(results.keys(), key=lambda k: results[k])
        best_acc = results[best_param]
        improvement = best_acc - baseline_acc
        
        print(f"\n{technique}:")
        print(f"  Best parameter: {best_param}")
        print(f"  Best accuracy: {best_acc:.2f}%")
        print(f"  Improvement: {improvement:+.2f}%")
        
        summary_data.append({
            'Technique': technique,
            'Best Parameter': best_param,
            'Test Accuracy': best_acc,
            'Improvement': improvement
        })
    
    # Save results
    df = pd.DataFrame(summary_data)
    csv_path = Path(PATHS['results_dir']) / 'stage3_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nSaved results to {csv_path}")
    
    # Save for ablation study
    summary = {
        'l2_results': {k: v['test_acc'] for k, v in l2_results.items()},
        'dropout_results': {k: v['test_acc'] for k, v in dropout_results.items()},
        'baseline_accuracy': baseline_acc
    }
    
    summary_path = Path(PATHS['results_dir']) / 'stage3_summary.pt'
    torch.save(summary, summary_path)
    
    print("\n" + "=" * 60)
    print("STAGE 3 COMPLETED")
    print("=" * 60)
    print("\nNext step: Run stage4_semi_supervised.py")


if __name__ == "__main__":
    main()