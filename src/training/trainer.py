# Main trainer class
"""
Main Training Module for Enhanced DTA Project
Unified trainer for all models with memory optimization.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import wandb

# DeepSpeed is disabled for now due to compatibility issues
DEEPSPEED_AVAILABLE = False
from typing import Dict, Any, Optional, Tuple, List
from tqdm import tqdm
from .memory_efficient import MemoryOptimizer, clear_gpu_cache
from .metrics import DTAMetrics
from ..utils.logging_utils import setup_logger, log_memory_usage


class DTATrainer:
    """Unified trainer for drug-target affinity prediction models."""
    
    def __init__(self, model: nn.Module, config: Dict[str, Any]):
        """Initialize trainer.
        
        Args:
            model: Model to train
            config: Training configuration
        """
        self.model = model
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Setup logging
        self.logger = setup_logger(
            name=f"DTATrainer_{model.__class__.__name__}",
            log_file=os.path.join(config.get('log_dir', './logs'), 'training.log')
        )
        
        # Training parameters
        self.epochs = config.get('max_epochs', 10)
        self.learning_rate = config.get('learning_rate', 2e-4)
        self.weight_decay = config.get('weight_decay', 0.01)
        self.warmup_steps = config.get('warmup_steps', 100)
        self.gradient_clip_norm = config.get('gradient_clip_norm', 1.0)
        
        # Memory optimization
        self.memory_optimizer = MemoryOptimizer(config)
        self.use_deepspeed = config.get('use_deepspeed', True) and DEEPSPEED_AVAILABLE
        self.gradient_checkpointing = config.get('gradient_checkpointing', True)
        self.mixed_precision = config.get('mixed_precision', True)
        
        # Logging and checkpointing
        self.log_interval = config.get('log_interval', 10)
        self.eval_interval = config.get('eval_interval', 100)
        self.save_interval = config.get('save_interval', 500)
        self.checkpoint_dir = config.get('checkpoint_dir', './checkpoints')
        
        # Early stopping
        self.patience = config.get('patience', 5)
        self.min_delta = config.get('min_delta', 0.001)
        
        # Initialize training components
        self._setup_training_components()
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        # Metrics tracker
        self.metrics = DTAMetrics()
        
        self.logger.info(f"DTATrainer initialized for {model.__class__.__name__}")
        
    def _setup_training_components(self):
        """Setup optimizer, scheduler, and other training components."""
        # Setup model for training
        if self.gradient_checkpointing and hasattr(self.model, 'enable_gradient_checkpointing'):
            self.model.enable_gradient_checkpointing()
        
        # Setup optimizer
        if self.use_deepspeed:
            # DeepSpeed will setup optimizer
            self.optimizer = None
            self.scheduler = None
        else:
            # Manual optimizer setup
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                eps=1e-8
            )
            
            # Setup scheduler
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=self.warmup_steps,
                T_mult=2,
                eta_min=1e-7
            )
        
        # Setup loss function
        self.criterion = nn.MSELoss()
        
        # Setup mixed precision scaler
        if self.mixed_precision and not self.use_deepspeed:
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None
        
        # Setup tensorboard writer
        self.writer = SummaryWriter(
            log_dir=os.path.join(self.config.get('log_dir', './logs'), 'tensorboard')
        )
        
        # Setup wandb if configured
        if self.config.get('use_wandb', False):
            wandb.init(
                project=self.config.get('wandb_project', 'enhanced-dta'),
                config=self.config,
                name=f"{self.model.__class__.__name__}_run"
            )
    
    def _setup_deepspeed(self, train_loader: DataLoader):
        """Setup DeepSpeed training.
        
        Args:
            train_loader: Training data loader
        """
        if DEEPSPEED_AVAILABLE:
            raise NotImplementedError("DeepSpeed support is currently disabled")
        else:
            self.logger.warning("DeepSpeed is not available. Using standard training.")
        
    def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> Dict[str, List[float]]:
        """Main training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Optional validation data loader
            
        Returns:
            Training history dictionary
        """
        self.logger.info("Starting training...")
        
        # Setup DeepSpeed if enabled
        if self.use_deepspeed:
            self._setup_deepspeed(train_loader)
        else:
            self.model.to(self.device)
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': [],
            'memory_usage': []
        }
        
        # Training loop
        for epoch in range(self.epochs):
            self.current_epoch = epoch
            
            # Training phase
            train_loss = self._train_epoch(train_loader)
            history['train_loss'].append(train_loss)
            
            # Validation phase
            if val_loader is not None:
                val_loss, val_metrics = self._validate_epoch(val_loader)
                history['val_loss'].append(val_loss)
                
                # Check for improvement
                if val_loss < self.best_val_loss - self.min_delta:
                    self.best_val_loss = val_loss
                    self.patience_counter = 0
                    self._save_checkpoint(is_best=True)
                else:
                    self.patience_counter += 1
                
                # Early stopping
                if self.patience_counter >= self.patience:
                    self.logger.info(f"Early stopping triggered after epoch {epoch+1}")
                    break
            
            # Log epoch results
            self._log_epoch_results(epoch, train_loss, val_loss if val_loader else None)
            
            # Record learning rate
            if self.use_deepspeed:
                lr = self.model_engine.get_lr()[0]
            else:
                lr = self.optimizer.param_groups[0]['lr']
            history['learning_rate'].append(lr)
            
            # Record memory usage
            memory_usage = log_memory_usage(self.logger)
            history['memory_usage'].append(memory_usage.get('allocated_gb', 0))
            
            # Save checkpoint
            if (epoch + 1) % (self.epochs // 5) == 0:  # Save every 20% of training
                self._save_checkpoint()
        
        self.logger.info("Training completed!")
        
        # Cleanup
        if hasattr(self, 'writer'):
            self.writer.close()
        
        if self.config.get('use_wandb', False):
            wandb.finish()
        
        return history
    
    def _train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Average training loss
        """
        if self.use_deepspeed:
            self.model_engine.train()
        else:
            self.model.train()
        
        total_loss = 0.0
        num_batches = len(train_loader)
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {self.current_epoch+1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            # Training step
            loss = self._training_step(batch)
            total_loss += loss
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss:.4f}',
                'avg_loss': f'{total_loss/(batch_idx+1):.4f}',
                'lr': f'{self._get_current_lr():.2e}'
            })
            
            # Logging
            if self.global_step % self.log_interval == 0:
                self._log_training_step(loss, batch_idx, num_batches)
            
            # Memory cleanup
            if self.global_step % 50 == 0:
                clear_gpu_cache()
            
            self.global_step += 1
        
        return total_loss / num_batches
    
    def _training_step(self, batch: Dict[str, Any]) -> float:
        """Single training step.
        
        Args:
            batch: Training batch
            
        Returns:
            Loss value
        """
        if self.use_deepspeed:
            return self._deepspeed_training_step(batch)
        else:
            return self._standard_training_step(batch)
    
    def _deepspeed_training_step(self, batch: Dict[str, Any]) -> float:
        """DeepSpeed training step.
        
        Args:
            batch: Training batch
            
        Returns:
            Loss value
        """
        # Forward pass
        if 'drug_data' in batch and 'protein_data' in batch:
            # DoubleSG model
            predictions = self.model_engine(batch['drug_data'], batch['protein_data'])
        else:
            # ESM2 models
            predictions = self.model_engine(batch['protein_sequences'])
        
        # Calculate loss
        targets = batch['affinities'].unsqueeze(1) if len(batch['affinities'].shape) == 1 else batch['affinities']
        loss = self.criterion(predictions, targets)
        
        # Backward pass
        self.model_engine.backward(loss)
        self.model_engine.step()
        
        return loss.item()
    
    def _standard_training_step(self, batch: Dict[str, Any]) -> float:
        """Standard training step.
        
        Args:
            batch: Training batch
            
        Returns:
            Loss value
        """
        self.optimizer.zero_grad()
        
        # Forward pass with mixed precision
        if self.mixed_precision:
            with torch.cuda.amp.autocast():
                if 'drug_data' in batch and 'protein_data' in batch:
                    predictions = self.model(batch['drug_data'], batch['protein_data'])
                else:
                    predictions = self.model(batch['protein_sequences'])
                
                targets = batch['affinities'].unsqueeze(1) if len(batch['affinities'].shape) == 1 else batch['affinities']
                loss = self.criterion(predictions, targets)
            
            # Backward pass
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
            
            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Standard forward pass
            if 'drug_data' in batch and 'protein_data' in batch:
                predictions = self.model(batch['drug_data'], batch['protein_data'])
            else:
                predictions = self.model(batch['protein_sequences'])
            
            targets = batch['affinities'].unsqueeze(1) if len(batch['affinities'].shape) == 1 else batch['affinities']
            loss = self.criterion(predictions, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
            
            # Optimizer step
            self.optimizer.step()
        
        # Scheduler step
        if self.scheduler is not None:
            self.scheduler.step()
        
        return loss.item()
    
    def _validate_epoch(self, val_loader: DataLoader) -> Tuple[float, Dict[str, float]]:
        """Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Tuple of (validation loss, metrics dictionary)
        """
        if self.use_deepspeed:
            self.model_engine.eval()
        else:
            self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                batch = self._move_batch_to_device(batch)
                
                # Forward pass
                if self.use_deepspeed:
                    if 'drug_data' in batch and 'protein_data' in batch:
                        predictions = self.model_engine(batch['drug_data'], batch['protein_data'])
                    else:
                        predictions = self.model_engine(batch['protein_sequences'])
                else:
                    if 'drug_data' in batch and 'protein_data' in batch:
                        predictions = self.model(batch['drug_data'], batch['protein_data'])
                    else:
                        predictions = self.model(batch['protein_sequences'])
                
                # Calculate loss
                targets = batch['affinities'].unsqueeze(1) if len(batch['affinities'].shape) == 1 else batch['affinities']
                loss = self.criterion(predictions, targets)
                total_loss += loss.item()
                
                # Collect predictions and targets for metrics
                all_predictions.extend(predictions.cpu().numpy().flatten())
                all_targets.extend(targets.cpu().numpy().flatten())
        
        # Calculate metrics
        avg_loss = total_loss / len(val_loader)
        metrics = self.metrics.calculate_all_metrics(
            np.array(all_targets), 
            np.array(all_predictions)
        )
        
        return avg_loss, metrics
    
    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move batch to appropriate device.
        
        Args:
            batch: Input batch
            
        Returns:
            Batch moved to device
        """
        device_batch = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                device_batch[key] = value.to(self.device)
            elif hasattr(value, 'to'):  # PyTorch Geometric Data
                device_batch[key] = value.to(self.device)
            else:
                device_batch[key] = value  # Keep lists/strings as is
        
        return device_batch
    
    def _get_current_lr(self) -> float:
        """Get current learning rate."""
        if self.use_deepspeed:
            return self.model_engine.get_lr()[0]
        else:
            return self.optimizer.param_groups[0]['lr']
    
    def _log_training_step(self, loss: float, batch_idx: int, num_batches: int):
        """Log training step information."""
        # Console logging
        self.logger.info(
            f"Epoch {self.current_epoch+1}/{self.epochs}, "
            f"Batch {batch_idx+1}/{num_batches}, "
            f"Loss: {loss:.4f}, "
            f"LR: {self._get_current_lr():.2e}"
        )
        
        # TensorBoard logging
        self.writer.add_scalar('Loss/Train_Step', loss, self.global_step)
        self.writer.add_scalar('Learning_Rate', self._get_current_lr(), self.global_step)
        
        # Wandb logging
        if self.config.get('use_wandb', False):
            wandb.log({
                'train_loss_step': loss,
                'learning_rate': self._get_current_lr(),
                'epoch': self.current_epoch,
                'global_step': self.global_step
            })
    
    def _log_epoch_results(self, epoch: int, train_loss: float, val_loss: Optional[float]):
        """Log epoch results."""
        log_msg = f"Epoch {epoch+1}/{self.epochs} - Train Loss: {train_loss:.4f}"
        
        if val_loss is not None:
            log_msg += f", Val Loss: {val_loss:.4f}"
        
        self.logger.info(log_msg)
        
        # TensorBoard logging
        self.writer.add_scalar('Loss/Train_Epoch', train_loss, epoch)
        if val_loss is not None:
            self.writer.add_scalar('Loss/Val_Epoch', val_loss, epoch)
        
        # Wandb logging
        if self.config.get('use_wandb', False):
            log_dict = {
                'epoch': epoch,
                'train_loss_epoch': train_loss,
            }
            if val_loss is not None:
                log_dict['val_loss_epoch'] = val_loss
            wandb.log(log_dict)
    
    def _save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint.
        
        Args:
            is_best: Whether this is the best checkpoint
        """
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Prepare checkpoint data
        if self.use_deepspeed:
            # DeepSpeed handles checkpointing differently
            checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{self.current_epoch}")
            self.model_engine.save_checkpoint(checkpoint_path)
        else:
            checkpoint = {
                'epoch': self.current_epoch,
                'global_step': self.global_step,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                'best_val_loss': self.best_val_loss,
                'config': self.config
            }
            
            # Save regular checkpoint
            checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{self.current_epoch}.pt")
            torch.save(checkpoint, checkpoint_path)
            
            # Save best checkpoint
            if is_best:
                best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
                torch.save(checkpoint, best_path)
                self.logger.info(f"Best model saved to {best_path}")
        
        self.logger.info(f"Checkpoint saved at epoch {self.current_epoch+1}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        if self.use_deepspeed:
            # DeepSpeed checkpoint loading
            self.model_engine.load_checkpoint(checkpoint_path)
        else:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            if checkpoint['scheduler_state_dict'] and self.scheduler:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            self.current_epoch = checkpoint['epoch']
            self.global_step = checkpoint['global_step']
            self.best_val_loss = checkpoint['best_val_loss']
        
        self.logger.info(f"Checkpoint loaded from {checkpoint_path}")
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """Evaluate model on test set.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Dictionary of evaluation metrics
        """
        self.logger.info("Starting evaluation...")
        
        if self.use_deepspeed:
            self.model_engine.eval()
        else:
            self.model.eval()
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluation"):
                batch = self._move_batch_to_device(batch)
                
                # Forward pass
                if self.use_deepspeed:
                    if 'drug_data' in batch and 'protein_data' in batch:
                        predictions = self.model_engine(batch['drug_data'], batch['protein_data'])
                    else:
                        predictions = self.model_engine(batch['protein_sequences'])
                else:
                    if 'drug_data' in batch and 'protein_data' in batch:
                        predictions = self.model(batch['drug_data'], batch['protein_data'])
                    else:
                        predictions = self.model(batch['protein_sequences'])
                
                targets = batch['affinities'].unsqueeze(1) if len(batch['affinities'].shape) == 1 else batch['affinities']
                
                all_predictions.extend(predictions.cpu().numpy().flatten())
                all_targets.extend(targets.cpu().numpy().flatten())
        
        # Calculate comprehensive metrics
        metrics = self.metrics.calculate_all_metrics(
            np.array(all_targets), 
            np.array(all_predictions)
        )
        
        # Log results
        self.logger.info("Evaluation Results:")
        for metric_name, value in metrics.items():
            self.logger.info(f"  {metric_name}: {value:.4f}")
        
        return metrics
