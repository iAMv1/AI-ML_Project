# Evaluation metrics
"""
Metrics Module for Enhanced DTA Project
Comprehensive evaluation metrics for drug-target affinity prediction.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Union, Optional
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging


class DTAMetrics:
    """Comprehensive metrics calculator for drug-target affinity prediction."""
    
    def __init__(self):
        """Initialize metrics calculator."""
        self.logger = logging.getLogger(__name__)
    
    def calculate_all_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate all available metrics.
        
        Args:
            y_true: True affinity values
            y_pred: Predicted affinity values
            
        Returns:
            Dictionary of all metrics
        """
        metrics = {}
        
        try:
            # Regression metrics
            metrics.update(self.calculate_regression_metrics(y_true, y_pred))
            
            # Correlation metrics
            metrics.update(self.calculate_correlation_metrics(y_true, y_pred))
            
            # Concordance metrics
            metrics.update(self.calculate_concordance_metrics(y_true, y_pred))
            
            # Error distribution metrics
            metrics.update(self.calculate_error_metrics(y_true, y_pred))
            
        except Exception as e:
            self.logger.error(f"Error calculating metrics: {e}")
            metrics['error'] = str(e)
        
        return metrics
    
    def calculate_regression_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of regression metrics
        """
        return {
            'mse': calculate_mse(y_true, y_pred),
            'rmse': calculate_rmse(y_true, y_pred),
            'mae': calculate_mae(y_true, y_pred),
            'r2': calculate_r2_score(y_true, y_pred)
        }
    
    def calculate_correlation_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate correlation metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of correlation metrics
        """
        pearson_r, pearson_p = calculate_pearson_correlation(y_true, y_pred)
        spearman_r, spearman_p = stats.spearmanr(y_true, y_pred)
        
        return {
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'spearman_r': spearman_r,
            'spearman_p': spearman_p
        }
    
    def calculate_concordance_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate concordance metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of concordance metrics
        """
        ci = calculate_concordance_index(y_true, y_pred)
        
        return {
            'concordance_index': ci
        }
    
    def calculate_error_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate error distribution metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of error metrics
        """
        errors = y_pred - y_true
        
        return {
            'mean_error': np.mean(errors),
            'std_error': np.std(errors),
            'median_error': np.median(errors),
            'max_error': np.max(np.abs(errors)),
            'error_percentile_95': np.percentile(np.abs(errors), 95)
        }
    
    def calculate_binned_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                num_bins: int = 5) -> Dict[str, Dict[str, float]]:
        """Calculate metrics for different affinity ranges.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            num_bins: Number of bins to create
            
        Returns:
            Dictionary of metrics for each bin
        """
        # Create bins based on true values
        bin_edges = np.linspace(y_true.min(), y_true.max(), num_bins + 1)
        bin_indices = np.digitize(y_true, bin_edges) - 1
        
        binned_metrics = {}
        
        for i in range(num_bins):
            mask = bin_indices == i
            if np.sum(mask) > 10:  # Only calculate if enough samples
                bin_true = y_true[mask]
                bin_pred = y_pred[mask]
                
                binned_metrics[f'bin_{i}'] = {
                    'range': f"{bin_edges[i]:.2f}-{bin_edges[i+1]:.2f}",
                    'count': np.sum(mask),
                    'mse': calculate_mse(bin_true, bin_pred),
                    'mae': calculate_mae(bin_true, bin_pred),
                    'pearson_r': calculate_pearson_correlation(bin_true, bin_pred)[0]
                }
        
        return binned_metrics


# Individual metric functions
def calculate_mse(y_true: Union[np.ndarray, torch.Tensor], 
                  y_pred: Union[np.ndarray, torch.Tensor]) -> float:
    """Calculate Mean Squared Error.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        MSE value
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    
    return float(mean_squared_error(y_true, y_pred))


def calculate_rmse(y_true: Union[np.ndarray, torch.Tensor], 
                   y_pred: Union[np.ndarray, torch.Tensor]) -> float:
    """Calculate Root Mean Squared Error.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        RMSE value
    """
    mse = calculate_mse(y_true, y_pred)
    return float(np.sqrt(mse))


def calculate_mae(y_true: Union[np.ndarray, torch.Tensor], 
                  y_pred: Union[np.ndarray, torch.Tensor]) -> float:
    """Calculate Mean Absolute Error.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        MAE value
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    
    return float(mean_absolute_error(y_true, y_pred))


def calculate_r2_score(y_true: Union[np.ndarray, torch.Tensor], 
                       y_pred: Union[np.ndarray, torch.Tensor]) -> float:
    """Calculate R² Score.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        R² value
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    
    return float(r2_score(y_true, y_pred))


def calculate_pearson_correlation(y_true: Union[np.ndarray, torch.Tensor], 
                                 y_pred: Union[np.ndarray, torch.Tensor]) -> Tuple[float, float]:
    """Calculate Pearson correlation coefficient.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Tuple of (correlation coefficient, p-value)
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    
    # Handle edge cases
    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return 0.0, 1.0
    
    r, p = stats.pearsonr(y_true, y_pred)
    return float(r), float(p)


def calculate_concordance_index(y_true: Union[np.ndarray, torch.Tensor], 
                               y_pred: Union[np.ndarray, torch.Tensor]) -> float:
    """Calculate Concordance Index (C-index).
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Concordance index value
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    
    n = len(y_true)
    if n < 2:
        return 0.5
    
    concordant = 0
    total_pairs = 0
    
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] != y_true[j]:  # Only consider pairs with different true values
                total_pairs += 1
                
                # Check if predictions agree with true ordering
                if ((y_true[i] > y_true[j]) and (y_pred[i] > y_pred[j])) or \
                   ((y_true[i] < y_true[j]) and (y_pred[i] < y_pred[j])):
                    concordant += 1
                elif y_pred[i] == y_pred[j]:  # Tie in predictions
                    concordant += 0.5
    
    if total_pairs == 0:
        return 0.5
    
    return float(concordant / total_pairs)


def calculate_threshold_metrics(y_true: Union[np.ndarray, torch.Tensor], 
                               y_pred: Union[np.ndarray, torch.Tensor],
                               threshold: float = 7.0) -> Dict[str, float]:
    """Calculate classification metrics using a threshold.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        threshold: Threshold for binary classification
        
    Returns:
        Dictionary of classification metrics
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    
    # Convert to binary
    y_true_binary = (y_true >= threshold).astype(int)
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    # Calculate metrics
    tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
    tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
    fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
    fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))
    
    # Avoid division by zero
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'true_positives': tp,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn
    }


class MetricsTracker:
    """Track metrics over training epochs."""
    
    def __init__(self):
        """Initialize metrics tracker."""
        self.metrics_history = {}
        self.best_metrics = {}
        self.current_epoch = 0
    
    def update(self, metrics: Dict[str, float], epoch: int = None):
        """Update metrics for current epoch.
        
        Args:
            metrics: Dictionary of metrics
            epoch: Epoch number (optional)
        """
        if epoch is not None:
            self.current_epoch = epoch
        
        # Store metrics for this epoch
        for metric_name, value in metrics.items():
            if metric_name not in self.metrics_history:
                self.metrics_history[metric_name] = []
            self.metrics_history[metric_name].append(value)
        
        # Update best metrics
        for metric_name, value in metrics.items():
            if metric_name not in self.best_metrics:
                self.best_metrics[metric_name] = {'value': value, 'epoch': self.current_epoch}
            else:
                # For most metrics, higher is better; for error metrics, lower is better
                is_better = False
                if 'error' in metric_name.lower() or 'mse' in metric_name.lower() or 'mae' in metric_name.lower():
                    is_better = value < self.best_metrics[metric_name]['value']
                else:
                    is_better = value > self.best_metrics[metric_name]['value']
                
                if is_better:
                    self.best_metrics[metric_name] = {'value': value, 'epoch': self.current_epoch}
    
    def get_best_metrics(self) -> Dict[str, Dict[str, Union[float, int]]]:
        """Get best metrics achieved so far.
        
        Returns:
            Dictionary of best metrics with epochs
        """
        return self.best_metrics.copy()
    
    def get_current_metrics(self) -> Dict[str, float]:
        """Get metrics for current epoch.
        
        Returns:
            Dictionary of current metrics
        """
        current_metrics = {}
        for metric_name, history in self.metrics_history.items():
            if history:
                current_metrics[metric_name] = history[-1]
        return current_metrics
    
    def get_metrics_summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary statistics for all metrics.
        
        Returns:
            Dictionary of metric summaries
        """
        summary = {}
        for metric_name, history in self.metrics_history.items():
            if history:
                summary[metric_name] = {
                    'mean': np.mean(history),
                    'std': np.std(history),
                    'min': np.min(history),
                    'max': np.max(history),
                    'current': history[-1]
                }
        return summary
