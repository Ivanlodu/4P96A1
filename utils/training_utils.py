"""
Training utilities including optimization, early stopping, and learning rate scheduling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import time


class EarlyStopping:
    """
    Early stopping to stop training when validation error increases
    Uses the criterion: E_V > E_V_bar + sigma_E_V
    """
    
    def __init__(self, patience=10, min_delta=0.001, window_size=5):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            window_size: Window size for moving average and std calculation
        """
        self.patience = patience
        self.min_delta = min_delta
        self.window_size = window_size
        
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.val_losses = []
    
    def __call__(self, val_loss):
        """
        Check if training should stop
        
        Args:
            val_loss: Current validation loss
        
        Returns:
            True if training should stop, False otherwise
        """
        self.val_losses.append(val_loss)
        
        # Need at least window_size losses to compute stats
        if len(self.val_losses) < self.window_size:
            return False
        
        # Get recent losses
        recent_losses = self.val_losses[-self.window_size:]
        
        # Compute moving average and standard deviation
        mean_loss = np.mean(recent_losses)
        std_loss = np.std(recent_losses)
        
        # Check criterion: E_V > E_V_bar + sigma_E_V
        threshold = mean_loss + std_loss
        
        if val_loss > threshold + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        else:
            self.counter = 0
        
        # Also track absolute best
        if self.best_loss is None or val_loss < self.best_loss:
            self.best_loss = val_loss
        
        return False


class LearningRateScheduler:
    """Learning rate scheduling"""
    
    def __init__(self, optimizer, schedule_type='step', 
                 decay_factor=0.5, decay_epochs=20, gamma=0.95):
        """
        Args:
            optimizer: PyTorch optimizer
            schedule_type: 'step' or 'exponential'
            decay_factor: Factor to reduce LR (for step decay)
            decay_epochs: Epochs between LR reductions (for step decay)
            gamma: Decay rate (for exponential decay)
        """
        self.optimizer = optimizer
        self.schedule_type = schedule_type
        self.decay_factor = decay_factor
        self.decay_epochs = decay_epochs
        self.gamma = gamma
        self.epoch = 0
        self.initial_lr = optimizer.param_groups[0]['lr']
    
    def step(self):
        """Update learning rate"""
        self.epoch += 1
        
        if self.schedule_type == 'step':
            if self.epoch % self.decay_epochs == 0:
                new_lr = self.optimizer.param_groups[0]['lr'] * self.decay_factor
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = new_lr
                return new_lr
        
        elif self.schedule_type == 'exponential':
            new_lr = self.initial_lr * (self.gamma ** self.epoch)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = new_lr
            return new_lr
        
        return self.optimizer.param_groups[0]['lr']
    
    def get_lr(self):
        """Get current learning rate"""
        return self.optimizer.param_groups[0]['lr']


class Trainer:
    """
    Trainer class for neural network training
    """
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Args:
            model: Neural network model
            device: Device to train on
        """
        self.model = model.to(device)
        self.device = device
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
    
    def train_epoch(self, train_loader, optimizer, criterion, l2_lambda=0.0):
        """
        Train for one epoch
        
        Args:
            train_loader: Training data loader
            optimizer: Optimizer
            criterion: Loss function
            l2_lambda: L2 regularization coefficient
        
        Returns:
            Average loss and accuracy for the epoch
        """
        self.model.train()
        
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # Flatten images
            data = data.view(data.size(0), -1)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            output = self.model(data)
            
            # Compute loss
            loss = criterion(output, target)
            
            # Add L2 regularization if specified
            if l2_lambda > 0:
                l2_reg = torch.tensor(0., device=self.device)
                for param in self.model.parameters():
                    l2_reg += torch.norm(param, 2) ** 2
                loss += (l2_lambda / 2) * l2_reg
            
            # Backward pass
            loss.backward()
            
            # Update weights
            optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def evaluate(self, data_loader, criterion):
        """
        Evaluate model on data
        
        Args:
            data_loader: Data loader
            criterion: Loss function
        
        Returns:
            Average loss and accuracy
        """
        self.model.eval()
        
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                # Flatten images
                data = data.view(data.size(0), -1)
                
                # Forward pass
                output = self.model(data)
                
                # Compute loss
                loss = criterion(output, target)
                
                # Track metrics
                total_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        avg_loss = total_loss / len(data_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def train(self, train_loader, val_loader, epochs, learning_rate, 
              momentum=0.9, l2_lambda=0.0, early_stopping=None, 
              lr_scheduler=None, verbose=True):
        """
        Complete training loop
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs
            learning_rate: Initial learning rate
            momentum: Momentum coefficient
            l2_lambda: L2 regularization coefficient
            early_stopping: EarlyStopping object (optional)
            lr_scheduler: LearningRateScheduler object (optional)
            verbose: Whether to print progress
        
        Returns:
            Training history
        """
        # Setup optimizer and loss
        optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=momentum)
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        start_time = time.time()
        
        for epoch in range(epochs):
            # Train
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion, l2_lambda)
            
            # Validate
            val_loss, val_acc = self.evaluate(val_loader, criterion)
            
            # Update learning rate
            if lr_scheduler is not None:
                current_lr = lr_scheduler.step()
            else:
                current_lr = learning_rate
            
            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            # Print progress
            if verbose and (epoch + 1) % 5 == 0:
                print(f'Epoch {epoch+1}/{epochs} - '
                      f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                      f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, '
                      f'LR: {current_lr:.6f}')
            
            # Early stopping check
            if early_stopping is not None:
                if early_stopping(val_loss):
                    if verbose:
                        print(f'Early stopping triggered at epoch {epoch+1}')
                    break
        
        training_time = time.time() - start_time
        
        if verbose:
            print(f'\nTraining completed in {training_time:.2f} seconds')
        
        return self.history, training_time
    
    def predict(self, data_loader):
        """
        Get predictions for data
        
        Args:
            data_loader: Data loader
        
        Returns:
            Predictions and true labels
        """
        self.model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, target in data_loader:
                data = data.to(self.device)
                
                # Flatten images
                data = data.view(data.size(0), -1)
                
                # Forward pass
                output = self.model(data)
                pred = output.argmax(dim=1)
                
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(target.numpy())
        
        return np.array(all_preds), np.array(all_labels)
    
    def save_model(self, filepath):
        """Save model weights"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'history': self.history
        }, filepath)
    
    def load_model(self, filepath):
        """Load model weights"""
        checkpoint = torch.load(filepath)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if 'history' in checkpoint:
            self.history = checkpoint['history']


def consistency_loss(outputs_aug, outputs_clean, mask=None):
    """
    Compute consistency loss between augmented and clean predictions
    
    Args:
        outputs_aug: Outputs for augmented data
        outputs_clean: Outputs for clean data
        mask: Optional mask for which samples to include
    
    Returns:
        Consistency loss
    """
    # Convert to probabilities
    probs_aug = torch.softmax(outputs_aug, dim=1)
    probs_clean = torch.softmax(outputs_clean, dim=1)
    
    # MSE between probabilities
    loss = F.mse_loss(probs_aug, probs_clean.detach(), reduction='none')
    loss = loss.sum(dim=1)
    
    if mask is not None:
        loss = loss * mask
        loss = loss.sum() / (mask.sum() + 1e-8)
    else:
        loss = loss.mean()
    
    return loss


def get_consistency_weight(epoch, total_epochs, rampup_type='sigmoid', max_weight=1.0):
    """
    Get consistency weight with warm-up schedule
    
    Args:
        epoch: Current epoch
        total_epochs: Total warmup epochs
        rampup_type: 'linear', 'sigmoid', or 'exponential'
        max_weight: Maximum weight value
    
    Returns:
        Consistency weight
    """
    if epoch >= total_epochs:
        return max_weight
    
    progress = epoch / total_epochs
    
    if rampup_type == 'linear':
        return max_weight * progress
    
    elif rampup_type == 'sigmoid':
        # Sigmoid ramp-up
        return max_weight * np.exp(-5 * (1 - progress) ** 2)
    
    elif rampup_type == 'exponential':
        return max_weight * (progress ** 2)
    
    else:
        return max_weight * progress