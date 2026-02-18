"""
Stage 2: Supervised Neural Network Baseline

This script:
1. Creates feedforward neural network
2. Tests different weight initializations
3. Trains baseline model using only labeled data
4. Implements early stopping
5. Runs multiple experiments with different seeds
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report

from config import *
from utils.data_utils import load_fashion_mnist, create_data_loaders
from utils.model_utils import create_model, test_different_initializations
from utils.training_utils import Trainer, EarlyStopping
from utils.visualization import (
    plot_training_history, create_results_table,
    plot_confusion_matrix, plot_weight_magnitude_distribution,
    plot_multiple_runs
)


def run_single_experiment(train_loader, val_loader, test_loader, seed, config):
    """
    Run a single training experiment
    
    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        seed: Random seed
        config: Configuration dictionary
    
    Returns:
        Dictionary with results
    """
    print(f"\n{'='*60}")
    print(f"Running experiment with seed: {seed}")
    print(f"{'='*60}")
    
    # Set seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create model
    model = create_model(config)
    print(f"\nModel architecture:")
    print(f"  Input size: {config['input_size']}")
    print(f"  Hidden layers: {config['hidden_layers']}")
    print(f"  Output size: {config['output_size']}")
    print(f"  Activation: {config['activation']}")
    print(f"  Total parameters: {model.get_num_parameters():,}")
    
    # Create trainer
    trainer = Trainer(model)
    
    # Setup early stopping
    early_stopping = None
    if TRAINING_CONFIG['early_stopping']:
        early_stopping = EarlyStopping(
            patience=TRAINING_CONFIG['patience'],
            min_delta=TRAINING_CONFIG['min_delta']
        )
    
    # Train
    print(f"\nTraining model...")
    history, training_time = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=TRAINING_CONFIG['epochs'],
        learning_rate=TRAINING_CONFIG['learning_rate'],
        momentum=TRAINING_CONFIG['momentum'],
        early_stopping=early_stopping,
        verbose=True
    )
    
    # Evaluate on test set
    print(f"\nEvaluating on test set...")
    import torch.nn as nn
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = trainer.evaluate(test_loader, criterion)
    
    print(f"\nResults:")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.2f}%")
    print(f"  Training time: {training_time:.2f} seconds")
    print(f"  Epochs completed: {len(history['train_loss'])}")
    
    # Get predictions for confusion matrix
    predictions, true_labels = trainer.predict(test_loader)
    
    return {
        'seed': seed,
        'test_loss': test_loss,
        'test_acc': test_acc,
        'training_time': training_time,
        'epochs': len(history['train_loss']),
        'history': history,
        'model': model,
        'predictions': predictions,
        'true_labels': true_labels
    }


def main():
    """Main function for Stage 2"""
    
    print("=" * 60)
    print("STAGE 2: Supervised Neural Network Baseline")
    print("=" * 60)
    
    # Load split indices
    print("\nLoading split indices...")
    split_path = Path(PATHS['data_dir']) / 'split_indices.pt'
    if not split_path.exists():
        print("Error: split_indices.pt not found. Run stage1_data_preparation.py first.")
        return
    
    split_indices = torch.load(split_path)
    
    # Load dataset
    print("\nLoading Fashion-MNIST dataset...")
    train_dataset, test_dataset = load_fashion_mnist(PATHS['data_dir'])
    full_dataset = torch.utils.data.ConcatDataset([train_dataset, test_dataset])
    
    # Create data loaders
    print("\nCreating data loaders...")
    loaders = create_data_loaders(
        full_dataset,
        split_indices,
        batch_size=TRAINING_CONFIG['batch_size'],
        preprocessing_method=PREPROCESSING_CONFIG['method1'],
        augmentation_config=AUGMENTATION_CONFIG
    )
    
    # Test different weight initializations (one time)
    print("\n" + "=" * 60)
    print("Testing Weight Initialization Methods")
    print("=" * 60)
    
    # Create sample input
    sample_batch, _ = next(iter(loaders['labeled']))
    sample_input = sample_batch[:1].view(1, -1)
    
    init_results = test_different_initializations(NETWORK_CONFIG, sample_input)
    
    # Choose best initialization (you can change this based on results)
    print(f"\nUsing initialization method: {TRAINING_CONFIG['init_method']}")
    
    # Run experiments with different seeds
    print("\n" + "=" * 60)
    print("Running Multiple Experiments")
    print("=" * 60)
    
    all_results = []
    all_histories = []
    
    for seed in RANDOM_SEEDS:
        result = run_single_experiment(
            loaders['labeled'],
            loaders['val'],
            loaders['test'],
            seed,
            NETWORK_CONFIG
        )
        all_results.append(result)
        all_histories.append(result['history'])
    
    # Aggregate results
    print("\n" + "=" * 60)
    print("Aggregated Results Across All Seeds")
    print("=" * 60)
    
    test_accs = [r['test_acc'] for r in all_results]
    test_losses = [r['test_loss'] for r in all_results]
    training_times = [r['training_time'] for r in all_results]
    
    print(f"\nTest Accuracy:")
    print(f"  Mean: {np.mean(test_accs):.2f}%")
    print(f"  Std:  {np.std(test_accs):.2f}%")
    print(f"  Min:  {np.min(test_accs):.2f}%")
    print(f"  Max:  {np.max(test_accs):.2f}%")
    
    print(f"\nTest Loss:")
    print(f"  Mean: {np.mean(test_losses):.4f}")
    print(f"  Std:  {np.std(test_losses):.4f}")
    
    print(f"\nTraining Time:")
    print(f"  Mean: {np.mean(training_times):.2f} seconds")
    print(f"  Std:  {np.std(training_times):.2f} seconds")
    
    # Save results to CSV
    results_data = []
    for i, result in enumerate(all_results):
        results_data.append({
            'Stage': 'Stage 2 - Baseline',
            'Seed': result['seed'],
            'Test Accuracy': result['test_acc'],
            'Test Loss': result['test_loss'],
            'Training Time (s)': result['training_time'],
            'Epochs': result['epochs']
        })
    
    df = pd.DataFrame(results_data)
    csv_path = Path(PATHS['results_dir']) / 'stage2_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nSaved detailed results to {csv_path}")
    
    # Plot training histories
    print("\nGenerating visualizations...")
    
    # Plot individual runs
    for i, (result, seed) in enumerate(zip(all_results, RANDOM_SEEDS)):
        plot_training_history(
            result['history'],
            title=f"Training History (Seed: {seed})",
            save_path=Path(PATHS['figures_dir']) / f'stage2_history_seed{seed}.png'
        )
    
    # Plot all runs together
    plot_multiple_runs(
        all_histories,
        labels=[f'Seed {s}' for s in RANDOM_SEEDS],
        save_path=Path(PATHS['figures_dir']) / 'stage2_all_runs.png'
    )
    
    # Confusion matrix (using best model)
    best_idx = np.argmax(test_accs)
    best_result = all_results[best_idx]
    
    class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    cm = confusion_matrix(best_result['true_labels'], best_result['predictions'])
    plot_confusion_matrix(
        cm,
        class_names,
        save_path=Path(PATHS['figures_dir']) / 'stage2_confusion_matrix.png'
    )
    
    # Weight distribution
    plot_weight_magnitude_distribution(
        best_result['model'],
        save_path=Path(PATHS['figures_dir']) / 'stage2_weight_distribution.png'
    )
    
    # Classification report
    print("\n" + "=" * 60)
    print("Classification Report (Best Model)")
    print("=" * 60)
    print(classification_report(
        best_result['true_labels'],
        best_result['predictions'],
        target_names=class_names
    ))
    
    # Save best model
    print("\nSaving best model...")
    model_path = Path(PATHS['checkpoints_dir']) / 'stage2_best_model.pt'
    trainer = Trainer(best_result['model'])
    trainer.save_model(model_path)
    print(f"Saved to {model_path}")
    
    # Save summary for ablation study
    summary = {
        'configuration': 'Baseline (10% labeled, no preprocessing)',
        'mean_accuracy': np.mean(test_accs),
        'std_accuracy': np.std(test_accs),
        'mean_loss': np.mean(test_losses),
        'mean_time': np.mean(training_times)
    }
    
    summary_path = Path(PATHS['results_dir']) / 'stage2_summary.pt'
    torch.save(summary, summary_path)
    print(f"Saved summary to {summary_path}")
    
    print("\n" + "=" * 60)
    print("STAGE 2 COMPLETED")
    print("=" * 60)
    print(f"\nBaseline Performance: {np.mean(test_accs):.2f}% ± {np.std(test_accs):.2f}%")
    print("\nNext step: Run stage3_regularization.py")


if __name__ == "__main__":
    main()