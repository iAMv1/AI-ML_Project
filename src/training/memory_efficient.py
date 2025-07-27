# Memory optimization utilities
"""
Memory Optimization Utilities for Enhanced DTA Project
Comprehensive memory management for 8GB VRAM constraint.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List
import logging
import gc
import os
import psutil
from contextlib import contextmanager


class MemoryOptimizer:
    """Comprehensive memory optimization utilities."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize memory optimizer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Memory limits
        self.max_gpu_memory_gb = config.get('max_gpu_memory_gb', 8)
        self.memory_fraction = config.get('memory_fraction', 0.85)
        
        # Optimization settings
        self.gradient_checkpointing = config.get('gradient_checkpointing', True)
        self.cpu_offload = config.get('cpu_offload', True)
        self.mixed_precision = config.get('mixed_precision', True)
        
        # Setup environment
        self._setup_memory_environment()
        
    def _setup_memory_environment(self):
        """Setup memory optimization environment variables."""
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
        
        # Limit PyTorch memory usage
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(self.memory_fraction)
        
        self.logger.info("Memory optimization environment configured")
    
    def optimize_model_for_memory(self, model: nn.Module) -> nn.Module:
        """Apply memory optimizations to model.
        
        Args:
            model: Model to optimize
            
        Returns:
            Optimized model
        """
        # Enable gradient checkpointing if supported
        if self.gradient_checkpointing and hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            self.logger.info("Gradient checkpointing enabled")
        
        # Convert to half precision if specified
        if self.mixed_precision:
            model = model.half()
            self.logger.info("Model converted to half precision")
        
        return model
    
    def clear_cache(self):
        """Clear GPU and system memory cache."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # Clear Python garbage collection
        gc.collect()
        
        self.logger.debug("Memory cache cleared")
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get detailed memory usage information.
        
        Returns:
            Dictionary with memory usage statistics
        """
        memory_info = {}
        
        # GPU memory
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            memory_info.update({
                'gpu_allocated_gb': torch.cuda.memory_allocated(device) / 1024**3,
                'gpu_reserved_gb': torch.cuda.memory_reserved(device) / 1024**3,
                'gpu_max_allocated_gb': torch.cuda.max_memory_allocated(device) / 1024**3,
                'gpu_max_reserved_gb': torch.cuda.max_memory_reserved(device) / 1024**3,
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
    
    def check_memory_availability(self, required_gb: float) -> bool:
        """Check if required memory is available.
        
        Args:
            required_gb: Required memory in GB
            
        Returns:
            True if memory is available
        """
        memory_info = self.get_memory_usage()
        
        if torch.cuda.is_available():
            available_gpu = memory_info['gpu_total_gb'] - memory_info['gpu_allocated_gb']
            if available_gpu < required_gb:
                self.logger.warning(f"Insufficient GPU memory: {available_gpu:.2f}GB available, {required_gb:.2f}GB required")
                return False
        
        return True
    
    def optimize_batch_size(self, model: nn.Module, sample_batch: Dict, 
                          initial_batch_size: int = 8) -> int:
        """Automatically determine optimal batch size.
        
        Args:
            model: Model to test
            sample_batch: Sample batch for testing
            initial_batch_size: Starting batch size
            
        Returns:
            Optimal batch size
        """
        model.eval()
        batch_size = initial_batch_size
        
        while batch_size > 0:
            try:
                # Create test batch with current batch size
                test_batch = self._create_test_batch(sample_batch, batch_size)
                
                with torch.no_grad():
                    if 'drug_data' in test_batch and 'protein_data' in test_batch:
                        _ = model(test_batch['drug_data'], test_batch['protein_data'])
                    else:
                        _ = model(test_batch['protein_sequences'])
                
                self.logger.info(f"Optimal batch size determined: {batch_size}")
                return batch_size
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    batch_size = max(1, batch_size // 2)
                    self.clear_cache()
                else:
                    raise e
        
        return 1
    
    def _create_test_batch(self, sample_batch: Dict, batch_size: int) -> Dict:
        """Create test batch with specified size.
        
        Args:
            sample_batch: Sample batch to replicate
            batch_size: Desired batch size
            
        Returns:
            Test batch
        """
        test_batch = {}
        
        for key, value in sample_batch.items():
            if isinstance(value, torch.Tensor):
                # Repeat tensor to desired batch size
                if len(value.shape) > 0 and value.shape[0] > 0:
                    repeat_times = max(1, batch_size // value.shape[0])
                    test_batch[key] = value.repeat(repeat_times, *([1] * (len(value.shape) - 1)))[:batch_size]
                else:
                    test_batch[key] = value
            elif isinstance(value, list) and len(value) > 0:
                # Repeat list elements
                test_batch[key] = (value * (batch_size // len(value) + 1))[:batch_size]
            else:
                test_batch[key] = value
        
        return test_batch
    
    @contextmanager
    def memory_efficient_context(self):
        """Context manager for memory-efficient operations."""
        # Save current state
        original_gc_enabled = gc.isenabled()
        
        try:
            # Disable garbage collection temporarily
            gc.disable()
            
            # Clear cache before operation
            self.clear_cache()
            
            yield
            
        finally:
            # Restore garbage collection
            if original_gc_enabled:
                gc.enable()
            
            # Clear cache after operation
            self.clear_cache()
    
    def monitor_memory_usage(self, operation_name: str = ""):
        """Decorator to monitor memory usage of operations.
        
        Args:
            operation_name: Name of the operation being monitored
        """
        def decorator(func):
            def wrapper(*args, **kwargs):
                # Memory before
                memory_before = self.get_memory_usage()
                
                try:
                    result = func(*args, **kwargs)
                    
                    # Memory after
                    memory_after = self.get_memory_usage()
                    
                    # Log memory usage
                    if torch.cuda.is_available():
                        gpu_diff = memory_after['gpu_allocated_gb'] - memory_before['gpu_allocated_gb']
                        self.logger.info(f"{operation_name} GPU memory change: {gpu_diff:+.3f} GB")
                    
                    system_diff = memory_after['system_used_gb'] - memory_before['system_used_gb']
                    self.logger.info(f"{operation_name} System memory change: {system_diff:+.3f} GB")
                    
                    return result
                    
                except Exception as e:
                    self.logger.error(f"Error in {operation_name}: {e}")
                    self.clear_cache()
                    raise
            
            return wrapper
        return decorator


# Standalone utility functions
def setup_memory_optimization(config: Dict[str, Any]):
    """Setup global memory optimization settings.
    
    Args:
        config: Configuration dictionary
    """
    # Environment variables for memory optimization
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ['OMP_NUM_THREADS'] = str(config.get('cpu_threads', 4))
    os.environ['MKL_NUM_THREADS'] = str(config.get('cpu_threads', 4))
    
    # Set CUDA memory fraction
    if torch.cuda.is_available():
        memory_fraction = config.get('memory_fraction', 0.85)
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    
    logging.getLogger(__name__).info("Global memory optimization configured")


def clear_gpu_cache():
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()


def get_memory_usage(device: Optional[torch.device] = None) -> Dict[str, float]:
    """Get current memory usage.
    
    Args:
        device: CUDA device to check
        
    Returns:
        Dictionary with memory usage information
    """
    memory_info = {}
    
    if torch.cuda.is_available():
        device = device or torch.cuda.current_device()
        memory_info = {
            'allocated_gb': torch.cuda.memory_allocated(device) / 1024**3,
            'reserved_gb': torch.cuda.memory_reserved(device) / 1024**3,
            'max_allocated_gb': torch.cuda.max_memory_allocated(device) / 1024**3,
            'total_gb': torch.cuda.get_device_properties(device).total_memory / 1024**3
        }
    
    # System memory
    system_memory = psutil.virtual_memory()
    memory_info.update({
        'system_used_gb': system_memory.used / 1024**3,
        'system_available_gb': system_memory.available / 1024**3,
        'system_total_gb': system_memory.total / 1024**3
    })
    
    return memory_info


def optimize_model_for_memory(model: nn.Module, config: Dict[str, Any]) -> nn.Module:
    """Apply memory optimizations to a model.
    
    Args:
        model: Model to optimize
        config: Configuration dictionary
        
    Returns:
        Optimized model
    """
    logger = logging.getLogger(__name__)
    
    # Gradient checkpointing
    if config.get('gradient_checkpointing', True) and hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")
    
    # Mixed precision
    if config.get('mixed_precision', True):
        model = model.half()
        logger.info("Model converted to half precision")
    
    return model


class CPUOffloader:
    """Utility for offloading tensors to CPU."""
    
    def __init__(self, max_gpu_tensors: int = 10):
        """Initialize CPU offloader.
        
        Args:
            max_gpu_tensors: Maximum number of tensors to keep on GPU
        """
        self.max_gpu_tensors = max_gpu_tensors
        self.gpu_tensors = []
        self.cpu_tensors = {}
        self.tensor_counter = 0
    
    def offload_to_cpu(self, tensor: torch.Tensor, name: str = None) -> str:
        """Offload tensor to CPU.
        
        Args:
            tensor: Tensor to offload
            name: Optional name for the tensor
            
        Returns:
            Tensor identifier
        """
        if name is None:
            name = f"tensor_{self.tensor_counter}"
            self.tensor_counter += 1
        
        # Move to CPU and store
        self.cpu_tensors[name] = tensor.cpu()
        
        # Remove from GPU tracking if present
        if name in self.gpu_tensors:
            self.gpu_tensors.remove(name)
        
        return name
    
    def load_to_gpu(self, name: str, device: torch.device = None) -> torch.Tensor:
        """Load tensor back to GPU.
        
        Args:
            name: Tensor identifier
            device: Target device
            
        Returns:
            Tensor on GPU
        """
        if name not in self.cpu_tensors:
            raise ValueError(f"Tensor {name} not found in CPU storage")
        
        device = device or torch.cuda.current_device()
        
        # Move to GPU
        tensor = self.cpu_tensors[name].to(device)
        
        # Manage GPU tensor limit
        if len(self.gpu_tensors) >= self.max_gpu_tensors:
            # Offload oldest tensor
            oldest = self.gpu_tensors.pop(0)
            if oldest != name:  # Don't re-offload the tensor we just loaded
                self.offload_to_cpu(tensor, oldest)
        
        self.gpu_tensors.append(name)
        
        return tensor
    
    def clear_cpu_cache(self):
        """Clear CPU tensor cache."""
        self.cpu_tensors.clear()
        self.gpu_tensors.clear()
        gc.collect()


# Memory monitoring decorators
def monitor_memory(operation_name: str = ""):
    """Decorator to monitor memory usage.
    
    Args:
        operation_name: Name of operation being monitored
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            logger = logging.getLogger(__name__)
            
            # Memory before
            memory_before = get_memory_usage()
            
            try:
                result = func(*args, **kwargs)
                
                # Memory after
                memory_after = get_memory_usage()
                
                # Log changes
                if torch.cuda.is_available():
                    gpu_diff = memory_after['allocated_gb'] - memory_before['allocated_gb']
                    logger.debug(f"{operation_name} GPU memory: {gpu_diff:+.3f} GB")
                
                return result
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    logger.error(f"OOM in {operation_name}: {e}")
                    clear_gpu_cache()
                raise
        
        return wrapper
    return decorator


@contextmanager
def memory_efficient_context():
    """Context manager for memory-efficient operations."""
    # Clear cache before
    clear_gpu_cache()
    
    try:
        yield
    finally:
        # Clear cache after
        clear_gpu_cache()
