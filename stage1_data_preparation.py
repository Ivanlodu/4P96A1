"""
Stage 1: Data Preparation and Preprocessing

This script:
1. Loads Fashion-MNIST dataset
2. Splits data appropriately
3. Implements and compares preprocessing methods
4. Implements data augmentation
5. Provides dataset statistics
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from config import *
from utils.data_utils import (
    load_fashion_mnist, split_dataset, print_dataset_statistics,
    create_data_loaders, PreprocessedDataset
)
from utils.visualization import plot_training_history


def compare_preprocessing_methods(dataset, sample_indices, methods=['minmax', 'zscore']):
    """
    Compare different preprocessing methods visually
    
    Args:
        dataset: Original dataset
        sample_indices: Indices of samples to visualize
        methods: List of preprocessing methods to compare
    """
    n_samples = min(5, len(sample_indices))
    n_methods = len(methods) + 1  # +1 for original
    
    fig, axes = plt.subplots(n_samples, n_methods, figsize=(3*n_methods, 3*n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i, idx in enumerate(sample_indices[:n_samples]):
        # Original image
        img, label = dataset[idx]
        if isinstance(img, torch.Tensor):
            img = img.numpy()
        
        axes[i, 0].imshow(img.squeeze(), cmap='gray')
        axes[i, 0].set_title(f'Original (Label: {label})')
        axes[i, 0].axis('off')
        
        # Preprocessed versions
        for j, method in enumerate(methods):
            preprocessed_dataset = PreprocessedDataset(
                dataset, preprocessing_method=method
            )
            processed_img, _ = preprocessed_dataset[idx]
            
            axes[i, j+1].imshow(processed_img.squeeze(), cmap='gray')
            axes[i, j+1].set_title(f'{method.upper()}')
            axes[i, j+1].axis('off')
    
    plt.suptitle('Preprocessing Methods Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = Path(PATHS['figures_dir']) / 'preprocessing_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved preprocessing comparison to {save_path}")
    plt.show()


def analyze_preprocessing_statistics(dataset, indices, methods):
    """
    Analyze statistics of preprocessed data
    
    Args:
        dataset: Original dataset
        indices: Indices to analyze
        methods: List of preprocessing methods
    """
    print("\n" + "=" * 60)
    print("Preprocessing Statistics Analysis")
    print("=" * 60)
    
    for method in methods:
        preprocessed_dataset = PreprocessedDataset(dataset, preprocessing_method=method)
        
        # Collect pixel values
        all_values = []
        for idx in indices[:1000]:  # Sample 1000 images
            img, _ = preprocessed_dataset[idx]
            all_values.extend(img.numpy().flatten())
        
        all_values = np.array(all_values)
        
        print(f"\n{method.upper()} Preprocessing:")
        print(f"  Mean: {all_values.mean():.4f}")
        print(f"  Std:  {all_values.std():.4f}")
        print(f"  Min:  {all_values.min():.4f}")
        print(f"  Max:  {all_values.max():.4f}")
    
    print("=" * 60)


def visualize_augmentations(dataset, augmentation_config, n_samples=3):
    """
    Visualize data augmentation effects
    
    Args:
        dataset: Original dataset
        augmentation_config: Augmentation configuration
        n_samples: Number of samples to show
    """
    from utils.data_utils import AugmentedDataset
    
    # Create augmented dataset
    aug_dataset = AugmentedDataset(dataset, augmentation_config, train=True)
    
    fig, axes = plt.subplots(n_samples, 6, figsize=(15, 3*n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n_samples):
        # Get original
        orig_img, label = dataset[i]
        if isinstance(orig_img, torch.Tensor):
            orig_img = orig_img.numpy()
        
        axes[i, 0].imshow(orig_img.squeeze(), cmap='gray')
        axes[i, 0].set_title(f'Original (Label: {label})')
        axes[i, 0].axis('off')
        
        # Show 5 augmented versions
        for j in range(1, 6):
            aug_img, _ = aug_dataset[i]
            if isinstance(aug_img, torch.Tensor):
                aug_img = aug_img.numpy()
            
            axes[i, j].imshow(aug_img.squeeze(), cmap='gray')
            axes[i, j].set_title(f'Augmented {j}')
            axes[i, j].axis('off')
    
    plt.suptitle('Data Augmentation Examples', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = Path(PATHS['figures_dir']) / 'augmentation_examples.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved augmentation examples to {save_path}")
    plt.show()


def main():
    """Main function for Stage 1"""
    
    print("=" * 60)
    print("STAGE 1: Data Preparation and Preprocessing")
    print("=" * 60)
    
    # Set random seed for first run
    seed = RANDOM_SEEDS[0]
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    print(f"\nUsing random seed: {seed}")
    
    # Load Fashion-MNIST
    print("\nLoading Fashion-MNIST dataset...")
    train_dataset, test_dataset = load_fashion_mnist(PATHS['data_dir'])
    
    # Combine for splitting
    full_dataset = torch.utils.data.ConcatDataset([train_dataset, test_dataset])
    print(f"Total samples: {len(full_dataset)}")
    
    # Split dataset
    print("\nSplitting dataset...")
    split_indices = split_dataset(
        full_dataset,
        test_ratio=DATA_CONFIG['test_split'],
        val_ratio=DATA_CONFIG['val_split'],
        labeled_ratio=DATA_CONFIG['labeled_ratio'],
        seed=seed
    )
    
    # Print statistics
    print_dataset_statistics(full_dataset, split_indices)
    
    # Compare preprocessing methods
    print("\nComparing preprocessing methods...")
    compare_preprocessing_methods(
        full_dataset, 
        split_indices['labeled'][:10],
        methods=[PREPROCESSING_CONFIG['method1'], PREPROCESSING_CONFIG['method2']]
    )
    
    # Analyze preprocessing statistics
    analyze_preprocessing_statistics(
        full_dataset,
        split_indices['labeled'],
        methods=[PREPROCESSING_CONFIG['method1'], PREPROCESSING_CONFIG['method2']]
    )
    
    # Visualize data augmentation
    print("\nVisualizing data augmentation...")
    visualize_augmentations(full_dataset, AUGMENTATION_CONFIG, n_samples=3)
    
    # Create and test data loaders
    print("\nCreating data loaders...")
    loaders = create_data_loaders(
        full_dataset,
        split_indices,
        batch_size=TRAINING_CONFIG['batch_size'],
        preprocessing_method=PREPROCESSING_CONFIG['method1'],
        augmentation_config=AUGMENTATION_CONFIG
    )
    
    print(f"\nData loader sizes:")
    print(f"  Labeled training: {len(loaders['labeled'])} batches")
    print(f"  Unlabeled training: {len(loaders['unlabeled'])} batches")
    print(f"  Validation: {len(loaders['val'])} batches")
    print(f"  Test: {len(loaders['test'])} batches")
    
    # Test a batch
    print("\nTesting data loading...")
    batch_data, batch_labels = next(iter(loaders['labeled']))
    print(f"Batch shape: {batch_data.shape}")
    print(f"Labels shape: {batch_labels.shape}")
    print(f"Data range: [{batch_data.min():.3f}, {batch_data.max():.3f}]")
    
    # Save split indices for later stages
    print("\nSaving split indices...")
    save_path = Path(PATHS['data_dir']) / 'split_indices.pt'
    torch.save(split_indices, save_path)
    print(f"Saved to {save_path}")
    
    print("\n" + "=" * 60)
    print("STAGE 1 COMPLETED")
    print("=" * 60)
    print("\nNext step: Run stage2_supervised_baseline.py")


if __name__ == "__main__":
    main()