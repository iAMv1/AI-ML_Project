"""
Logging Utilities for Enhanced DTA Project
Comprehensive logging setup and memory monitoring.
"""

import logging
import os
import sys
import time
import torch
import psutil
from typing import Dict, Optional, Any
from datetime import datetime
import json
from pathlib import Path


def setup_logger(name: str, log_file: Optional[str] = None, 
                level: str = "INFO", format_string: Optional[str] = None) -> logging.Logger:
    """Setup a logger with file and console handlers.
    
    Args:
        name: Logger name
        log_file: Optional log file path
        level: Logging level
        format_string: Optional custom format string
        
    Returns:
        Configured logger
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # Default format
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    formatter = logging.Formatter(format_string)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """Get existing logger or create a new one.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class MemoryLogger:
    """Logger specifically for memory usage monitoring."""
    
    def __init__(self, logger: logging.Logger):
        """Initialize memory logger.
        
        Args:
            logger: Base logger to use
        """
        self.logger = logger
        self.start_time = time.time()
        self.memory_history = []
    
    def log_current_memory(self, message: str = ""):
        """Log current memory usage.
        
        Args:
            message: Additional message to include
        """
        memory_info = self._get_memory_info()
        
        log_message = f"Memory Usage {message}: "
        if memory_info['gpu_available']:
            log_message += f"GPU: {memory_info['gpu_allocated_gb']:.2f}/{memory_info['gpu_total_gb']:.2f} GB, "
        log_message += f"System: {memory_info['system_used_gb']:.2f}/{memory_info['system_total_gb']:.2f} GB"
        
        self.logger.info(log_message)
        
        # Store in history
        self.memory_history.append({
            'timestamp': time.time(),
            'message': message,
            **memory_info
        })
        
        return memory_info
    
    def _get_memory_info(self) -> Dict[str, Any]:
        """Get comprehensive memory information.
        
        Returns:
            Dictionary with memory statistics
        """
        memory_info = {'gpu_available': torch.cuda.is_available()}
        
        # GPU memory
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            memory_info.update({
                'gpu_allocated_gb': torch.cuda.memory_allocated(device) / 1024**3,
                'gpu_reserved_gb': torch.cuda.memory_reserved(device) / 1024**3,
                'gpu_max_allocated_gb': torch.cuda.max_memory_allocated(device) / 1024**3,
                'gpu_total_gb': torch.cuda.get_device_properties(device).total_memory / 1024**3
            })
        
        # System memory
        system_memory = psutil.virtual_memory()
        memory_info.update({
            'system_total_gb': system_memory.total / 1024**3,
            'system_available_gb': system_memory.available / 1024**3,
            'system_used_gb': system_memory.used / 1024**3,
            'system_percent': system_memory.percent
        })
        
        return memory_info
    
    def get_memory_summary(self) -> Dict[str, Any]:
        """Get memory usage summary.
        
        Returns:
            Memory usage summary
        """
        if not self.memory_history:
            return {}
        
        current = self.memory_history[-1]
        peak_gpu = max(entry.get('gpu_allocated_gb', 0) for entry in self.memory_history)
        peak_system = max(entry.get('system_used_gb', 0) for entry in self.memory_history)
        
        return {
            'current_gpu_gb': current.get('gpu_allocated_gb', 0),
            'peak_gpu_gb': peak_gpu,
            'current_system_gb': current.get('system_used_gb', 0),
            'peak_system_gb': peak_system,
            'gpu_utilization': current.get('gpu_allocated_gb', 0) / current.get('gpu_total_gb', 1) * 100,
            'system_utilization': current.get('system_percent', 0),
            'monitoring_duration': time.time() - self.start_time
        }
    
    def save_memory_log(self, filename: str):
        """Save memory log to file.
        
        Args:
            filename: Output filename
        """
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        log_data = {
            'start_time': self.start_time,
            'end_time': time.time(),
            'summary': self.get_memory_summary(),
            'history': self.memory_history
        }
        
        with open(filename, 'w') as f:
            json.dump(log_data, f, indent=2)
        
        self.logger.info(f"Memory log saved to {filename}")


class TrainingLogger:
    """Specialized logger for training progress."""
    
    def __init__(self, logger: logging.Logger, log_dir: str = "./logs"):
        """Initialize training logger.
        
        Args:
            logger: Base logger
            log_dir: Directory for log files
        """
        self.logger = logger
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Training metrics storage
        self.training_metrics = []
        self.validation_metrics = []
        
        # Timing
        self.epoch_start_time = None
        self.training_start_time = time.time()
    
    def log_training_start(self, total_epochs: int, total_batches: int):
        """Log training start information.
        
        Args:
            total_epochs: Total number of epochs
            total_batches: Total number of batches
        """
        self.logger.info("="*50)
        self.logger.info("TRAINING STARTED")
        self.logger.info("="*50)
        self.logger.info(f"Total epochs: {total_epochs}")
        self.logger.info(f"Total batches per epoch: {total_batches}")
        self.logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info("="*50)
    
    def log_epoch_start(self, epoch: int, total_epochs: int):
        """Log epoch start.
        
        Args:
            epoch: Current epoch
            total_epochs: Total epochs
        """
        self.epoch_start_time = time.time()
        self.logger.info(f"\nEpoch {epoch+1}/{total_epochs} started")
    
    def log_batch_progress(self, epoch: int, batch_idx: int, total_batches: int, 
                          loss: float, learning_rate: float, 
                          log_interval: int = 10):
        """Log batch training progress.
        
        Args:
            epoch: Current epoch
            batch_idx: Current batch index
            total_batches: Total batches
            loss: Current loss
            learning_rate: Current learning rate
            log_interval: Logging interval
        """
        if batch_idx % log_interval == 0:
            progress = (batch_idx + 1) / total_batches * 100
            self.logger.info(
                f"Epoch {epoch+1} [{batch_idx+1}/{total_batches} ({progress:.1f}%)] "
                f"Loss: {loss:.6f}, LR: {learning_rate:.2e}"
            )
    
    def log_epoch_end(self, epoch: int, train_loss: float, 
                     val_loss: Optional[float] = None, 
                     metrics: Optional[Dict[str, float]] = None):
        """Log epoch end results.
        
        Args:
            epoch: Current epoch
            train_loss: Training loss
            val_loss: Validation loss
            metrics: Additional metrics
        """
        epoch_time = time.time() - self.epoch_start_time if self.epoch_start_time else 0
        
        log_message = f"Epoch {epoch+1} completed in {epoch_time:.2f}s - "
        log_message += f"Train Loss: {train_loss:.6f}"
        
        if val_loss is not None:
            log_message += f", Val Loss: {val_loss:.6f}"
        
        if metrics:
            metric_strs = [f"{k}: {v:.4f}" for k, v in metrics.items()]
            log_message += f", {', '.join(metric_strs)}"
        
        self.logger.info(log_message)
        
        # Store metrics
        epoch_data = {
            'epoch': epoch,
            'timestamp': time.time(),
            'epoch_time': epoch_time,
            'train_loss': train_loss
        }
        
        if val_loss is not None:
            epoch_data['val_loss'] = val_loss
        
        if metrics:
            epoch_data.update(metrics)
        
        self.training_metrics.append(epoch_data)
    
    def log_training_end(self, best_epoch: Optional[int] = None, 
                        best_loss: Optional[float] = None):
        """Log training completion.
        
        Args:
            best_epoch: Best epoch number
            best_loss: Best validation loss
        """
        total_time = time.time() - self.training_start_time
        
        self.logger.info("="*50)
        self.logger.info("TRAINING COMPLETED")
        self.logger.info("="*50)
        self.logger.info(f"Total training time: {total_time:.2f}s ({total_time/3600:.2f}h)")
        
        if best_epoch is not None and best_loss is not None:
            self.logger.info(f"Best epoch: {best_epoch+1}")
            self.logger.info(f"Best validation loss: {best_loss:.6f}")
        
        self.logger.info(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info("="*50)
    
    def save_training_log(self, filename: Optional[str] = None):
        """Save training metrics to file.
        
        Args:
            filename: Output filename
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = self.log_dir / f"training_log_{timestamp}.json"
        
        log_data = {
            'training_start_time': self.training_start_time,
            'training_end_time': time.time(),
            'total_training_time': time.time() - self.training_start_time,
            'training_metrics': self.training_metrics,
            'validation_metrics': self.validation_metrics
        }
        
        with open(filename, 'w') as f:
            json.dump(log_data, f, indent=2)
        
        self.logger.info(f"Training log saved to {filename}")


def log_memory_usage(logger: logging.Logger, message: str = "") -> Dict[str, float]:
    """Log current memory usage.
    
    Args:
        logger: Logger to use
        message: Additional message
        
    Returns:
        Memory usage dictionary
    """
    memory_info = {}
    
    # GPU memory
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(device) / 1024**3
        reserved = torch.cuda.memory_reserved(device) / 1024**3
        total = torch.cuda.get_device_properties(device).total_memory / 1024**3
        
        memory_info.update({
            'allocated_gb': allocated,
            'reserved_gb': reserved,
            'total_gb': total,
            'utilization_percent': allocated / total * 100
        })
        
        gpu_msg = f"GPU: {allocated:.2f}/{total:.2f} GB ({allocated/total*100:.1f}%)"
    else:
        gpu_msg = "GPU: Not available"
    
    # System memory
    system_memory = psutil.virtual_memory()
    system_used = system_memory.used / 1024**3
    system_total = system_memory.total / 1024**3
    
    memory_info.update({
        'system_used_gb': system_used,
        'system_total_gb': system_total,
        'system_percent': system_memory.percent
    })
    
    system_msg = f"System: {system_used:.2f}/{system_total:.2f} GB ({system_memory.percent:.1f}%)"
    
    # Log message
    full_message = f"Memory Usage{' - ' + message if message else ''}: {gpu_msg}, {system_msg}"
    logger.info(full_message)
    
    return memory_info


def log_training_progress(logger: logging.Logger, epoch: int, batch_idx: int, 
                         total_batches: int, loss: float, **kwargs):
    """Log training progress with additional metrics.
    
    Args:
        logger: Logger to use
        epoch: Current epoch
        batch_idx: Current batch index
        total_batches: Total batches
        loss: Current loss
        **kwargs: Additional metrics to log
    """
    progress = (batch_idx + 1) / total_batches * 100
    
    message = f"Epoch {epoch+1} [{batch_idx+1}/{total_batches} ({progress:.1f}%)] Loss: {loss:.6f}"
    
    # Add additional metrics
    if kwargs:
        metrics_str = ", ".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" 
                               for k, v in kwargs.items())
        message += f", {metrics_str}"
    
    logger.info(message)


class FileRotatingHandler(logging.FileHandler):
    """File handler that rotates based on size."""
    
    def __init__(self, filename: str, max_size: int = 10*1024*1024, backup_count: int = 5):
        """Initialize rotating file handler.
        
        Args:
            filename: Log file name
            max_size: Maximum file size in bytes
            backup_count: Number of backup files to keep
        """
        super().__init__(filename)
        self.max_size = max_size
        self.backup_count = backup_count
    
    def emit(self, record):
        """Emit a log record with rotation check."""
        # Check if file needs rotation
        if os.path.exists(self.baseFilename):
            if os.path.getsize(self.baseFilename) >= self.max_size:
                self.doRollover()
        
        super().emit(record)
    
    def doRollover(self):
        """Perform file rotation."""
        if self.stream:
            self.stream.close()
            self.stream = None
        
        # Rotate files
        for i in range(self.backup_count - 1, 0, -1):
            sfn = f"{self.baseFilename}.{i}"
            dfn = f"{self.baseFilename}.{i + 1}"
            if os.path.exists(sfn):
                if os.path.exists(dfn):
                    os.remove(dfn)
                os.rename(sfn, dfn)
        
        # Move current file to .1
        dfn = f"{self.baseFilename}.1"
        if os.path.exists(dfn):
            os.remove(dfn)
        if os.path.exists(self.baseFilename):
            os.rename(self.baseFilename, dfn)
        
        # Reopen stream
        self.stream = self._open()


# Context managers for logging
class LoggingContext:
    """Context manager for temporary logging configuration."""
    
    def __init__(self, logger: logging.Logger, level: str):
        """Initialize logging context.
        
        Args:
            logger: Logger to modify
            level: Temporary logging level
        """
        self.logger = logger
        self.new_level = getattr(logging, level.upper())
        self.old_level = logger.level
    
    def __enter__(self):
        """Enter context."""
        self.logger.setLevel(self.new_level)
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context."""
        self.logger.setLevel(self.old_level)


def with_logging_level(level: str):
    """Decorator to temporarily change logging level.
    
    Args:
        level: Temporary logging level
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            # Get logger from function or create one
            if hasattr(func, '__self__') and hasattr(func.__self__, 'logger'):
                logger = func.__self__.logger
            else:
                logger = logging.getLogger(func.__name__)
            
            with LoggingContext(logger, level):
                return func(*args, **kwargs)
        
        return wrapper
    return decorator
