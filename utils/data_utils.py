"""
Data loading, preprocessing, and augmentation utilities
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
import random


class PreprocessedDataset(Dataset):
    """Wrapper dataset that applies preprocessing to data"""
    
    def __init__(self, dataset, preprocessing_method='minmax', minmax_range=(0, 1)):
        self.dataset = dataset
        self.preprocessing_method = preprocessing_method
        self.minmax_range = minmax_range
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        data, label = self.dataset[idx]
        
        # Convert to numpy if tensor
        if isinstance(data, torch.Tensor):
            data = data.numpy()
        
        # Apply preprocessing
        if self.preprocessing_method == 'minmax':
            data = self.minmax_scaling(data)
        elif self.preprocessing_method == 'zscore':
            data = self.zscore_normalization(data)
        elif self.preprocessing_method == 'per_sample':
            data = self.per_sample_normalization(data)
        
        return torch.FloatTensor(data), label
    
    def minmax_scaling(self, data):
        """Min-max scaling to specified range"""
        min_val, max_val = self.minmax_range
        data_min = data.min()
        data_max = data.max()
        
        if data_max - data_min == 0:
            return np.full_like(data, (min_val + max_val) / 2)
        
        # Scale to [0, 1] first
        scaled = (data - data_min) / (data_max - data_min)
        # Then scale to desired range
        scaled = scaled * (max_val - min_val) + min_val
        return scaled
    
    def zscore_normalization(self, data):
        """Z-score normalization (zero mean, unit variance)"""
        mean = data.mean()
        std = data.std()
        
        if std == 0:
            return data - mean
        
        return (data - mean) / std
    
    def per_sample_normalization(self, data):
        """Normalize to unit length"""
        norm = np.linalg.norm(data.flatten())
        if norm == 0:
            return data
        return data / norm


class AugmentedDataset(Dataset):
    """Dataset with data augmentation for images"""
    
    def __init__(self, dataset, augmentation_config, train=True):
        self.dataset = dataset
        self.train = train
        self.config = augmentation_config
        
        # Build augmentation pipeline
        self.transform = self._build_transforms()
    
    def _build_transforms(self):
        """Build transformation pipeline"""
        transform_list = []
        
        if self.train:
            # Random horizontal flip
            if self.config.get('horizontal_flip', False):
                transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
            
            # Random crop with padding
            if self.config.get('random_crop', False):
                padding = self.config.get('crop_padding', 4)
                transform_list.append(transforms.RandomCrop(28, padding=padding))
            
            # Random rotation
            if self.config.get('rotation_degrees', 0) > 0:
                degrees = self.config.get('rotation_degrees', 15)
                transform_list.append(transforms.RandomRotation(degrees))
        
        # Convert to tensor if not already
        transform_list.append(transforms.ToTensor())
        
        # Add noise during training
        if self.train and self.config.get('noise_std', 0) > 0:
            transform_list.append(AddGaussianNoise(std=self.config['noise_std']))
        
        return transforms.Compose(transform_list)
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        data, label = self.dataset[idx]
        
        # Apply transforms
        if isinstance(data, torch.Tensor):
            # Convert back to PIL for transforms
            data = transforms.ToPILImage()(data)
        
        data = self.transform(data)
        
        return data, label


class AddGaussianNoise:
    """Add Gaussian noise to tensor"""
    
    def __init__(self, mean=0., std=1.):
        self.mean = mean
        self.std = std
    
    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean


class SemiSupervisedDataset(Dataset):
    """Dataset that handles labeled and unlabeled data"""
    
    def __init__(self, dataset, labeled_indices, unlabeled_indices):
        self.dataset = dataset
        self.labeled_indices = labeled_indices
        self.unlabeled_indices = unlabeled_indices
        self.all_indices = labeled_indices + unlabeled_indices
    
    def __len__(self):
        return len(self.all_indices)
    
    def __getitem__(self, idx):
        real_idx = self.all_indices[idx]
        data, label = self.dataset[real_idx]
        
        # Mark if this sample is labeled or unlabeled
        is_labeled = real_idx in self.labeled_indices
        
        if not is_labeled:
            # Use -1 to indicate unlabeled
            label = -1
        
        return data, label, is_labeled


def load_fashion_mnist(data_dir='./data'):
    """Load Fashion-MNIST dataset"""
    
    # Download and load training data
    train_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )
    
    # Download and load test data
    test_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )
    
    return train_dataset, test_dataset


def split_dataset(dataset, test_ratio=0.1, val_ratio=0.1, labeled_ratio=0.2, seed=42):
    """
    Split dataset into test, validation, labeled training, and unlabeled training sets
    
    Args:
        dataset: Full dataset
        test_ratio: Ratio for test set (default 0.1)
        val_ratio: Ratio for validation set (default 0.1)
        labeled_ratio: Ratio of training pool to use as labeled (default 0.2)
        seed: Random seed
    
    Returns:
        Dictionary with indices for each split
    """
    np.random.seed(seed)
    random.seed(seed)
    
    n_samples = len(dataset)
    indices = list(range(n_samples))
    np.random.shuffle(indices)
    
    # Calculate split sizes
    test_size = int(n_samples * test_ratio)
    val_size = int(n_samples * val_ratio)
    train_pool_size = n_samples - test_size - val_size
    
    # Split indices
    test_indices = indices[:test_size]
    val_indices = indices[test_size:test_size + val_size]
    train_pool_indices = indices[test_size + val_size:]
    
    # Further split training pool into labeled and unlabeled
    labeled_size = int(train_pool_size * labeled_ratio)
    labeled_indices = train_pool_indices[:labeled_size]
    unlabeled_indices = train_pool_indices[labeled_size:]
    
    return {
        'test': test_indices,
        'val': val_indices,
        'labeled': labeled_indices,
        'unlabeled': unlabeled_indices,
        'train_pool': train_pool_indices
    }


def get_class_distribution(dataset, indices):
    """Get class distribution for given indices"""
    labels = []
    for idx in indices:
        _, label = dataset[idx]
        labels.append(label)
    
    unique, counts = np.unique(labels, return_counts=True)
    return dict(zip(unique, counts))


def create_data_loaders(dataset, split_indices, batch_size=128, 
                       preprocessing_method='minmax', augmentation_config=None):
    """
    Create data loaders for all splits
    
    Args:
        dataset: Full dataset
        split_indices: Dictionary with indices for each split
        batch_size: Batch size for training
        preprocessing_method: Method for preprocessing
        augmentation_config: Configuration for data augmentation
    
    Returns:
        Dictionary of data loaders
    """
    
    # Create subset datasets
    test_subset = Subset(dataset, split_indices['test'])
    val_subset = Subset(dataset, split_indices['val'])
    labeled_subset = Subset(dataset, split_indices['labeled'])
    unlabeled_subset = Subset(dataset, split_indices['unlabeled'])
    
    # Apply preprocessing
    test_processed = PreprocessedDataset(test_subset, preprocessing_method)
    val_processed = PreprocessedDataset(val_subset, preprocessing_method)
    labeled_processed = PreprocessedDataset(labeled_subset, preprocessing_method)
    unlabeled_processed = PreprocessedDataset(unlabeled_subset, preprocessing_method)
    
    # Apply augmentation (only for training)
    if augmentation_config is not None:
        labeled_augmented = AugmentedDataset(labeled_processed, augmentation_config, train=True)
        unlabeled_augmented = AugmentedDataset(unlabeled_processed, augmentation_config, train=True)
    else:
        labeled_augmented = labeled_processed
        unlabeled_augmented = unlabeled_processed
    
    # Create data loaders
    loaders = {
        'test': DataLoader(test_processed, batch_size=batch_size, shuffle=False),
        'val': DataLoader(val_processed, batch_size=batch_size, shuffle=False),
        'labeled': DataLoader(labeled_augmented, batch_size=batch_size, shuffle=True),
        'unlabeled': DataLoader(unlabeled_augmented, batch_size=batch_size, shuffle=True),
    }
    
    return loaders


def print_dataset_statistics(dataset, split_indices):
    """Print statistics about the dataset splits"""
    
    print("=" * 60)
    print("Dataset Statistics")
    print("=" * 60)
    
    print(f"\nTotal samples: {len(dataset)}")
    print(f"Test set: {len(split_indices['test'])} ({len(split_indices['test'])/len(dataset)*100:.1f}%)")
    print(f"Validation set: {len(split_indices['val'])} ({len(split_indices['val'])/len(dataset)*100:.1f}%)")
    print(f"Training pool: {len(split_indices['train_pool'])} ({len(split_indices['train_pool'])/len(dataset)*100:.1f}%)")
    print(f"  - Labeled: {len(split_indices['labeled'])} ({len(split_indices['labeled'])/len(dataset)*100:.1f}%)")
    print(f"  - Unlabeled: {len(split_indices['unlabeled'])} ({len(split_indices['unlabeled'])/len(dataset)*100:.1f}%)")
    
    print("\nClass distribution (Labeled data):")
    labeled_dist = get_class_distribution(dataset, split_indices['labeled'])
    for class_idx in sorted(labeled_dist.keys()):
        print(f"  Class {class_idx}: {labeled_dist[class_idx]} samples")
    
    print("\nClass distribution (Test data):")
    test_dist = get_class_distribution(dataset, split_indices['test'])
    for class_idx in sorted(test_dist.keys()):
        print(f"  Class {class_idx}: {test_dist[class_idx]} samples")
    
    print("=" * 60)