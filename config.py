"""
Configuration file for all hyperparameters and settings
"""

import os

# Random seeds for reproducibility
RANDOM_SEEDS = [1, 123, 12345]

# Data configuration
DATA_CONFIG = {
    'dataset': 'fashion-mnist',
    'test_split': 0.1,           # 10% for test set
    'val_split': 0.1,            # 10% for validation set
    'labeled_ratio': 0.2,        # 20% of training pool is labeled
    'image_size': (28, 28),
    'num_classes': 10,
}

# Preprocessing options
PREPROCESSING_CONFIG = {
    'method1': 'minmax',         # Options: 'minmax', 'zscore', 'per_sample'
    'method2': 'zscore',
    'minmax_range': [0, 1],      # or [-1, 1]
}

# Data augmentation
AUGMENTATION_CONFIG = {
    'horizontal_flip': True,
    'random_crop': True,
    'crop_padding': 4,
    'rotation_degrees': 15,
    'noise_std': 0.05,
}

# Network architecture
NETWORK_CONFIG = {
    'input_size': 28 * 28,       # 784 for Fashion-MNIST
    'hidden_layers': [512, 256], # Two hidden layers
    'output_size': 10,
    'activation': 'relu',        # Options: 'sigmoid', 'tanh', 'relu'
    'use_bias': True,
}

# Training configuration
TRAINING_CONFIG = {
    'batch_size': 128,
    'epochs': 100,
    'learning_rate': 0.01,
    'momentum': 0.9,
    'optimizer': 'sgd',          # Options: 'sgd', 'adam'
    
    # Early stopping
    'early_stopping': True,
    'patience': 10,
    'min_delta': 0.001,
    
    # Weight initialization
    'init_method': 'he',         # Options: 'uniform', 'normal', 'xavier', 'he'
}

# Stage 3: Regularization options
REGULARIZATION_CONFIG = {
    # L2 Regularization (Weight Decay)
    'l2_lambda': [1e-5, 1e-4, 1e-3, 1e-2],
    
    # Dropout
    'dropout_rates': [0.1, 0.25, 0.5],
    
    # Pruning
    'pruning_rates': [0.1, 0.25, 0.5],  # 10%, 25%, 50%
    
    # Learning rate scheduling
    'lr_schedule': 'step',       # Options: 'step', 'exponential'
    'lr_decay_factor': 0.5,
    'lr_decay_epochs': 20,
    'lr_gamma': 0.95,            # For exponential decay
}

# Stage 4: Semi-supervised learning
SEMI_SUPERVISED_CONFIG = {
    'method': 'consistency',     # Options: 'label_prop', 'co_training', 'consistency'
    
    # Label Propagation
    'lp_max_iter': 100,
    'lp_alpha': 0.99,
    'lp_kernel': 'rbf',
    'lp_gamma': 20,
    'lp_confidence_threshold': 0.8,
    
    # Co-Training
    'ct_pool_size': 100,
    'ct_growth_size': 20,
    'ct_confidence_threshold': 0.9,
    
    # Consistency Regularization
    'consistency_lambda': 1.0,
    'consistency_warmup_epochs': 10,
    'consistency_rampup': 'sigmoid',  # Options: 'linear', 'sigmoid', 'exponential'
}

# Paths
PATHS = {
    'data_dir': './data',
    'results_dir': './results',
    'models_dir': './models',
    'figures_dir': './results/figures',
    'checkpoints_dir': './models/checkpoints',
    'experiments_file': './results/experiments.csv',
}

# Create directories if they don't exist
for path in PATHS.values():
    if path.endswith('.csv'):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    else:
        os.makedirs(path, exist_ok=True)
