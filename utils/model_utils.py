"""
Neural network model implementations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FeedForwardNN(nn.Module):
    """
    Feedforward Neural Network with configurable architecture
    """
    
    def __init__(self, input_size, hidden_layers, output_size, 
                 activation='relu', use_bias=True, dropout_rate=0.0,
                 init_method='he'):
        """
        Args:
            input_size: Number of input features
            hidden_layers: List of hidden layer sizes, e.g., [512, 256]
            output_size: Number of output classes
            activation: Activation function ('relu', 'sigmoid', 'tanh')
            use_bias: Whether to use bias terms
            dropout_rate: Dropout rate (0 means no dropout)
            init_method: Weight initialization method
        """
        super(FeedForwardNN, self).__init__()
        
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.output_size = output_size
        self.activation_name = activation
        self.dropout_rate = dropout_rate
        self.init_method = init_method
        
        # Build layers
        layers = []
        layer_sizes = [input_size] + hidden_layers
        
        for i in range(len(layer_sizes) - 1):
            # Linear layer
            layer = nn.Linear(layer_sizes[i], layer_sizes[i + 1], bias=use_bias)
            
            # Initialize weights
            self._initialize_weights(layer)
            
            layers.append(layer)
            
            # Activation
            layers.append(self._get_activation())
            
            # Dropout
            if dropout_rate > 0:
                layers.append(nn.Dropout(p=dropout_rate))
        
        # Output layer
        output_layer = nn.Linear(layer_sizes[-1], output_size, bias=use_bias)
        self._initialize_weights(output_layer)
        layers.append(output_layer)
        
        # No activation on output (will use with softmax in loss)
        
        self.network = nn.Sequential(*layers)
    
    def _get_activation(self):
        """Get activation function"""
        if self.activation_name == 'relu':
            return nn.ReLU()
        elif self.activation_name == 'sigmoid':
            return nn.Sigmoid()
        elif self.activation_name == 'tanh':
            return nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {self.activation_name}")
    
    def _initialize_weights(self, layer):
        """Initialize layer weights"""
        if not isinstance(layer, nn.Linear):
            return
        
        if self.init_method == 'uniform':
            # Uniform initialization: [-1/sqrt(fan_in), 1/sqrt(fan_in)]
            fan_in = layer.weight.size(1)
            bound = 1.0 / np.sqrt(fan_in)
            nn.init.uniform_(layer.weight, -bound, bound)
            if layer.bias is not None:
                nn.init.uniform_(layer.bias, -bound, bound)
        
        elif self.init_method == 'normal':
            # Normal initialization with small variance
            nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)
        
        elif self.init_method == 'xavier':
            # Xavier/Glorot initialization
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)
        
        elif self.init_method == 'he':
            # He initialization (for ReLU)
            nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)
        
        else:
            raise ValueError(f"Unknown initialization method: {self.init_method}")
    
    def forward(self, x):
        """Forward pass"""
        # Flatten input if needed
        if len(x.shape) > 2:
            x = x.view(x.size(0), -1)
        
        return self.network(x)
    
    def get_num_parameters(self):
        """Get total number of parameters"""
        return sum(p.numel() for p in self.parameters())
    
    def get_weight_magnitudes(self):
        """Get statistics about weight magnitudes"""
        magnitudes = []
        for param in self.parameters():
            magnitudes.extend(param.data.abs().cpu().numpy().flatten())
        
        magnitudes = np.array(magnitudes)
        return {
            'mean': magnitudes.mean(),
            'std': magnitudes.std(),
            'min': magnitudes.min(),
            'max': magnitudes.max(),
            'median': np.median(magnitudes)
        }


class PrunedFeedForwardNN(FeedForwardNN):
    """
    Neural Network with magnitude-based pruning capability
    """
    
    def __init__(self, *args, **kwargs):
        super(PrunedFeedForwardNN, self).__init__(*args, **kwargs)
        self.masks = {}
        self._create_masks()
    
    def _create_masks(self):
        """Create masks for all weight matrices (initially all ones)"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                self.masks[name] = torch.ones_like(param.data)
    
    def prune_weights(self, pruning_rate):
        """
        Prune weights with smallest magnitudes
        
        Args:
            pruning_rate: Fraction of weights to prune (e.g., 0.25 for 25%)
        """
        # Collect all weights
        all_weights = []
        for name, param in self.named_parameters():
            if 'weight' in name:
                all_weights.extend(param.data.abs().cpu().numpy().flatten())
        
        all_weights = np.array(all_weights)
        
        # Find threshold (percentile corresponding to pruning rate)
        threshold = np.percentile(all_weights, pruning_rate * 100)
        
        # Update masks
        total_params = 0
        pruned_params = 0
        
        for name, param in self.named_parameters():
            if 'weight' in name:
                # Create mask: 1 for weights to keep, 0 for weights to prune
                mask = (param.data.abs() > threshold).float()
                self.masks[name] = mask
                
                total_params += param.numel()
                pruned_params += (mask == 0).sum().item()
        
        print(f"Pruned {pruned_params}/{total_params} parameters ({pruned_params/total_params*100:.2f}%)")
        
        # Apply masks
        self._apply_masks()
    
    def _apply_masks(self):
        """Apply masks to zero out pruned weights"""
        for name, param in self.named_parameters():
            if name in self.masks:
                param.data *= self.masks[name]
    
    def forward(self, x):
        """Forward pass with mask application"""
        self._apply_masks()
        return super(PrunedFeedForwardNN, self).forward(x)


def create_model(config, dropout_rate=0.0, pruning=False):
    """
    Factory function to create a model based on configuration
    
    Args:
        config: Network configuration dictionary
        dropout_rate: Dropout rate (0 means no dropout)
        pruning: Whether to use pruning-capable model
    
    Returns:
        Neural network model
    """
    model_class = PrunedFeedForwardNN if pruning else FeedForwardNN
    
    model = model_class(
        input_size=config['input_size'],
        hidden_layers=config['hidden_layers'],
        output_size=config['output_size'],
        activation=config['activation'],
        use_bias=config['use_bias'],
        dropout_rate=dropout_rate,
        init_method=config.get('init_method', 'he')
    )
    
    return model


def test_different_initializations(config, test_input):
    """
    Test different weight initialization methods
    
    Args:
        config: Network configuration
        test_input: Sample input tensor for testing
    
    Returns:
        Dictionary with initialization statistics
    """
    init_methods = ['uniform', 'normal', 'xavier', 'he']
    results = {}
    
    print("\n" + "=" * 60)
    print("Testing Weight Initialization Methods")
    print("=" * 60)
    
    for method in init_methods:
        config_copy = config.copy()
        config_copy['init_method'] = method
        
        model = create_model(config_copy)
        
        # Get weight statistics
        weight_stats = model.get_weight_magnitudes()
        
        # Test forward pass
        with torch.no_grad():
            output = model(test_input)
            output_stats = {
                'mean': output.mean().item(),
                'std': output.std().item(),
                'min': output.min().item(),
                'max': output.max().item()
            }
        
        results[method] = {
            'weight_stats': weight_stats,
            'output_stats': output_stats,
            'num_params': model.get_num_parameters()
        }
        
        print(f"\n{method.upper()} Initialization:")
        print(f"  Num parameters: {results[method]['num_params']:,}")
        print(f"  Weight magnitude - Mean: {weight_stats['mean']:.4f}, Std: {weight_stats['std']:.4f}")
        print(f"  Output - Mean: {output_stats['mean']:.4f}, Std: {output_stats['std']:.4f}")
    
    print("=" * 60)
    
    return results