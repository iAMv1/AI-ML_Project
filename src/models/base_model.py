"""
Base Model Class for Enhanced DTA Project
Provides common functionality for all models.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union, List
import logging
import os
import json


class BaseModel(nn.Module, ABC):
    """Abstract base class for all DTA models."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize base model.
        
        Args:
            config: Model configuration dictionary
        """
        super().__init__()
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Model metadata
        self.model_name = config.get('model_name', self.__class__.__name__)
        self.version = config.get('version', '1.0.0')
        
        # Training state
        self.is_training = True
        self.current_epoch = 0
        self.total_steps = 0
        
    @abstractmethod
    def forward(self, *args, **kwargs) -> torch.Tensor:
        """Forward pass - must be implemented by subclasses."""
        pass
    
    @abstractmethod
    def encode_drug(self, drug_data) -> torch.Tensor:
        """Encode drug data - must be implemented by subclasses."""
        pass
    
    @abstractmethod
    def encode_protein(self, protein_data) -> torch.Tensor:
        """Encode protein data - must be implemented by subclasses."""
        pass
    
    def get_num_parameters(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def get_trainable_parameters(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_size_mb(self) -> float:
        """Get model size in MB."""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.buffers())
        return (param_size + buffer_size) / 1024**2
    
    def print_model_info(self):
        """Print comprehensive model information."""
        total_params = self.get_num_parameters()
        trainable_params = self.get_trainable_parameters()
        model_size = self.get_model_size_mb()
        
        self.logger.info(f"Model: {self.model_name}")
        self.logger.info(f"Version: {self.version}")
        self.logger.info(f"Total parameters: {total_params:,}")
        self.logger.info(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
        self.logger.info(f"Model size: {model_size:.2f} MB")
        
        # Memory usage if on GPU
        if next(self.parameters()).is_cuda:
            device = next(self.parameters()).device
            memory_allocated = torch.cuda.memory_allocated(device) / 1024**3
            self.logger.info(f"GPU memory allocated: {memory_allocated:.2f} GB")
    
    def freeze_layers(self, layer_names: List[str]):
        """Freeze specific layers.
        
        Args:
            layer_names: List of layer names to freeze
        """
        frozen_params = 0
        for name, param in self.named_parameters():
            if any(layer_name in name for layer_name in layer_names):
                param.requires_grad = False
                frozen_params += param.numel()
        
        self.logger.info(f"Frozen {frozen_params:,} parameters in layers: {layer_names}")
    
    def unfreeze_layers(self, layer_names: List[str]):
        """Unfreeze specific layers.
        
        Args:
            layer_names: List of layer names to unfreeze
        """
        unfrozen_params = 0
        for name, param in self.named_parameters():
            if any(layer_name in name for layer_name in layer_names):
                param.requires_grad = True
                unfrozen_params += param.numel()
        
        self.logger.info(f"Unfrozen {unfrozen_params:,} parameters in layers: {layer_names}")
    
    def get_layer_names(self) -> List[str]:
        """Get list of all layer names."""
        return [name for name, _ in self.named_modules()]
    
    def save_model(self, save_path: str, save_config: bool = True, save_optimizer: Optional[torch.optim.Optimizer] = None):
        """Save model checkpoint.
        
        Args:
            save_path: Path to save model
            save_config: Whether to save model configuration
            save_optimizer: Optional optimizer to save
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Prepare checkpoint
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_name': self.model_name,
            'version': self.version,
            'config': self.config,
            'current_epoch': self.current_epoch,
            'total_steps': self.total_steps,
            'num_parameters': self.get_num_parameters(),
            'trainable_parameters': self.get_trainable_parameters()
        }
        
        # Add optimizer state if provided
        if save_optimizer is not None:
            checkpoint['optimizer_state_dict'] = save_optimizer.state_dict()
        
        # Save checkpoint
        torch.save(checkpoint, save_path)
        
        # Save configuration separately if requested
        if save_config:
            config_path = save_path.replace('.pt', '_config.json').replace('.pth', '_config.json')
            with open(config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
        
        self.logger.info(f"Model saved to {save_path}")
    
    @classmethod
    def load_model(cls, load_path: str, config: Optional[Dict] = None, strict: bool = True):
        """Load model checkpoint.
        
        Args:
            load_path: Path to load model from
            config: Optional config override
            strict: Whether to strictly enforce state dict keys
            
        Returns:
            Loaded model instance
        """
        checkpoint = torch.load(load_path, map_location='cpu')
        
        # Use provided config or load from checkpoint
        if config is None:
            config = checkpoint.get('config', {})
        
        # Create model instance
        model = cls(config)
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
        
        # Restore training state
        model.current_epoch = checkpoint.get('current_epoch', 0)
        model.total_steps = checkpoint.get('total_steps', 0)
        
        logger = logging.getLogger(cls.__name__)
        logger.info(f"Model loaded from {load_path}")
        logger.info(f"Epoch: {model.current_epoch}, Steps: {model.total_steps}")
        
        return model
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get detailed memory usage information.
        
        Returns:
            Dictionary with memory usage statistics
        """
        if not torch.cuda.is_available():
            return {'error': 'CUDA not available'}
        
        device = next(self.parameters()).device if self.parameters() else torch.device('cuda:0')
        
        return {
            'allocated_gb': torch.cuda.memory_allocated(device) / 1024**3,
            'reserved_gb': torch.cuda.memory_reserved(device) / 1024**3,
            'max_allocated_gb': torch.cuda.max_memory_allocated(device) / 1024**3,
            'max_reserved_gb': torch.cuda.max_memory_reserved(device) / 1024**3
        }
    
    def reset_memory_stats(self):
        """Reset CUDA memory statistics."""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
    
    def to_device(self, device: Union[str, torch.device]):
        """Move model to device with logging.
        
        Args:
            device: Target device
        """
        self.to(device)
        self.logger.info(f"Model moved to device: {device}")
        
        # Log memory usage if CUDA
        if torch.cuda.is_available() and 'cuda' in str(device):
            memory_info = self.get_memory_usage()
            self.logger.info(f"GPU memory allocated: {memory_info['allocated_gb']:.2f} GB")
    
    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing if supported."""
        if hasattr(self, 'gradient_checkpointing_enable'):
            self.gradient_checkpointing_enable()
            self.logger.info("Gradient checkpointing enabled")
        else:
            self.logger.warning("Gradient checkpointing not supported for this model")
    
    def disable_gradient_checkpointing(self):
        """Disable gradient checkpointing if supported."""
        if hasattr(self, 'gradient_checkpointing_disable'):
            self.gradient_checkpointing_disable()
            self.logger.info("Gradient checkpointing disabled")
    
    def set_dropout_rate(self, dropout_rate: float):
        """Set dropout rate for all dropout layers.
        
        Args:
            dropout_rate: New dropout rate
        """
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = dropout_rate
        
        self.logger.info(f"Dropout rate set to {dropout_rate}")
    
    def count_layers_by_type(self) -> Dict[str, int]:
        """Count layers by type.
        
        Returns:
            Dictionary with layer type counts
        """
        layer_counts = {}
        for module in self.modules():
            layer_type = type(module).__name__
            layer_counts[layer_type] = layer_counts.get(layer_type, 0) + 1
        
        return layer_counts
    
    def get_parameter_distribution(self) -> Dict[str, Any]:
        """Get parameter distribution statistics.
        
        Returns:
            Dictionary with parameter statistics
        """
        all_params = torch.cat([p.view(-1) for p in self.parameters()])
        
        return {
            'total_parameters': len(all_params),
            'mean': all_params.mean().item(),
            'std': all_params.std().item(),
            'min': all_params.min().item(),
            'max': all_params.max().item(),
            'abs_mean': all_params.abs().mean().item()
        }
    
    def validate_inputs(self, *args, **kwargs) -> bool:
        """Validate model inputs - can be overridden by subclasses.
        
        Returns:
            True if inputs are valid
        """
        # Basic validation - check for None inputs
        for arg in args:
            if arg is None:
                self.logger.error("None input detected")
                return False
        
        for key, value in kwargs.items():
            if value is None:
                self.logger.error(f"None input detected for {key}")
                return False
        
        return True
    
    def __repr__(self) -> str:
        """String representation of the model."""
        total_params = self.get_num_parameters()
        trainable_params = self.get_trainable_parameters()
        
        return (f"{self.__class__.__name__}(\n"
                f"  model_name={self.model_name},\n"
                f"  version={self.version},\n"
                f"  total_params={total_params:,},\n"
                f"  trainable_params={trainable_params:,}\n"
                f")")
