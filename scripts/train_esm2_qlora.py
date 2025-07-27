# Train ESM2-QLoRA
#!/usr/bin/env python3
"""
ESM2 QLoRA Training Script for Enhanced DTA Project
Memory-optimized training with 4-bit quantization for 8GB VRAM.
"""

import os
import sys
import argparse
import logging
import time
import json
from pathlib import Path
import yaml
import torch
import numpy as np
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.esm2_qlora import ESM2QLoRAModel
from data.dataset import DTADataModule
from training.trainer import DTATrainer
from training.memory_efficient import setup_memory_optimization, clear_gpu_cache
from training.metrics import DTAMetrics
from utils.logging_utils import setup_logger, log_memory_usage
from utils.visualization import plot_training_curves


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train ESM2 with QLoRA for drug-target affinity prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model configuration
    parser.add_argument('--model-config', type=str, default='config/model_configs.yaml',
                       help='Path to model configuration file')
    parser.add_argument('--training-config', type=str, default='config/training_configs.yaml',
                       help='Path to training configuration file')
    parser.add_argument('--deepspeed-config', type=str, default='config/deepspeed_config.json',
                       help='Path to DeepSpeed configuration file')
    
    # Data
    parser.add_argument('--data-dir', type=str, default='./data',
                       help='Data directory path')
    parser.add_argument('--processed-data', type=str, default='./data/processed/bindingdb_processed.csv',
                       help='Path to processed data file')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=4,
                       help='Training batch size (optimized for 8GB VRAM)')
    parser.add_argument('--learning-rate', type=float, default=2e-4,
                       help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.01,
                       help='Weight decay for regularization')
    parser.add_argument('--warmup-steps', type=int, default=100,
                       help='Number of warmup steps')
    
    # LoRA parameters
    parser.add_argument('--lora-r', type=int, default=8,
                       help='LoRA rank parameter')
    parser.add_argument('--lora-alpha', type=int, default=16,
                       help='LoRA alpha parameter')
    parser.add_argument('--lora-dropout', type=float, default=0.1,
                       help='LoRA dropout rate')
    
    # Memory optimization
    parser.add_argument('--use-deepspeed', action='store_true', default=True,
                       help='Use DeepSpeed for memory optimization')
    parser.add_argument('--gradient-checkpointing', action='store_true', default=True,
                       help='Enable gradient checkpointing')
    parser.add_argument('--mixed-precision', action='store_true', default=True,
                       help='Enable mixed precision training')
    parser.add_argument('--cpu-offload', action='store_true', default=True,
                       help='Offload optimizer states to CPU')
    
    # Monitoring and checkpoints
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints/esm2_qlora',
                       help='Directory to save checkpoints')
    parser.add_argument('--log-dir', type=str, default='./logs',
                       help='Directory for logs')
    parser.add_argument('--save-interval', type=int, default=500,
                       help='Steps between checkpoint saves')
    parser.add_argument('--eval-interval', type=int, default=100,
                       help='Steps between evaluations')
    parser.add_argument('--log-interval', type=int, default=10,
                       help='Steps between training logs')
    
    # Early stopping
    parser.add_argument('--patience', type=int, default=5,
                       help='Early stopping patience')
    parser.add_argument('--min-delta', type=float, default=0.001,
                       help='Minimum improvement for early stopping')
    
    # Weights & Biases
    parser.add_argument('--use-wandb', action='store_true',
                       help='Use Weights & Biases for logging')
    parser.add_argument('--wandb-project', type=str, default='enhanced-dta-esm2-qlora',
                       help='W&B project name')
    parser.add_argument('--wandb-run-name', type=str,
                       help='W&B run name (auto-generated if not provided)')
    
    # System
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loader workers')
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO', help='Logging level')
    
    # Resume training
    parser.add_argument('--resume', type=str,
                       help='Path to checkpoint to resume from')
    
    return parser.parse_args()


def load_configs(args):
    """Load configuration files."""
    configs = {}
    
    # Model config
    if os.path.exists(args.model_config):
        with open(args.model_config, 'r') as f:
            model_configs = yaml.safe_load(f)
            configs['model'] = model_configs.get('esm2_qlora', {})
    else:
        configs['model'] = {}
    
    # Training config
    if os.path.exists(args.training_config):
        with open(args.training_config, 'r') as f:
            configs['training'] = yaml.safe_load(f).get('training', {})
    else:
        configs['training'] = {}
    
    # Override with command line arguments
    configs['model'].update({
        'lora': {
            'r': args.lora_r,
            'lora_alpha': args.lora_alpha,
            'lora_dropout': args.lora_dropout,
            'target_modules': ['query', 'value'],
            'bias': 'none'
        }
    })
    
    configs['training'].update({
        'max_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'warmup_steps': args.warmup_steps,
        'use_deepspeed': args.use_deepspeed,
        'gradient_checkpointing': args.gradient_checkpointing,
        'mixed_precision': args.mixed_precision,
        'cpu_offload': args.cpu_offload,
        'checkpoint_dir': args.checkpoint_dir,
        'log_dir': args.log_dir,
        'save_interval': args.save_interval,
        'eval_interval': args.eval_interval,
        'log_interval': args.log_interval,
        'patience': args.patience,
        'min_delta': args.min_delta,
        'use_wandb': args.use_wandb,
        'wandb_project': args.wandb_project,
    })
    
    if args.wandb_run_name:
        configs['training']['wandb_run_name'] = args.wandb_run_name
    
    if args.use_deepspeed and os.path.exists(args.deepspeed_config):
        configs['deepspeed_config'] = args.deepspeed_config
    
    return configs


def setup_directories(args):
    """Create necessary directories."""
    directories = [
        args.checkpoint_dir,
        args.log_dir,
        os.path.join(args.log_dir, 'tensorboard'),
        './results/esm2_qlora'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def set_random_seeds(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def create_model(config: dict, logger):
    """Create ESM2 QLoRA model."""
    logger.info("Creating ESM2 QLoRA model...")
    
    model = ESM2QLoRAModel(config)
    
    # Print model information
    model.print_model_info()
    
    return model


def setup_data(args, logger):
    """Setup data loaders."""
    logger.info("Setting up data loaders...")
    
    if not os.path.exists(args.processed_data):
        raise FileNotFoundError(f"Processed data not found: {args.processed_data}")
    
    # Create data module
    data_config = {
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'train_split': 0.8,
        'val_split': 0.1,
        'test_split': 0.1,
        'max_protein_length': 1000,
        'max_smiles_length': 100,
        'cache_dir': os.path.join(args.data_dir, 'cache')
    }
    
    data_module = DTADataModule(args.processed_data, data_config)
    train_loader, val_loader, test_loader = data_module.get_dataloaders()
    
    logger.info(f"Data loaders created:")
    logger.info(f"  Training batches: {len(train_loader)}")
    logger.info(f"  Validation batches: {len(val_loader)}")
    logger.info(f"  Test batches: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader


def setup_trainer(model, configs, logger):
    """Setup trainer with all configurations."""
    logger.info("Setting up trainer...")
    
    trainer = DTATrainer(model, configs['training'])
    
    return trainer


def monitor_training_progress(trainer, epoch, train_loss, val_loss, logger):
    """Monitor and log training progress."""
    # Memory usage
    memory_info = log_memory_usage(logger, f"Epoch {epoch+1}")
    
    # Log to console
    logger.info(f"Epoch {epoch+1} completed:")
    logger.info(f"  Train Loss: {train_loss:.6f}")
    if val_loss is not None:
        logger.info(f"  Val Loss: {val_loss:.6f}")
    logger.info(f"  GPU Memory: {memory_info.get('allocated_gb', 0):.2f} GB")


def save_training_results(history, args, configs, logger):
    """Save training results and create visualizations."""
    logger.info("Saving training results...")
    
    results_dir = Path('./results/esm2_qlora')
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save training history
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    history_path = results_dir / f'training_history_{timestamp}.json'
    with open(history_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_history = {}
        for key, values in history.items():
            if isinstance(values, list):
                serializable_history[key] = values
            else:
                serializable_history[key] = [float(v) for v in values]
        
        json.dump(serializable_history, f, indent=2)
    
    # Save configuration
    config_path = results_dir / f'training_config_{timestamp}.json'
    with open(config_path, 'w') as f:
        json.dump({
            'args': vars(args),
            'configs': configs
        }, f, indent=2)
    
    # Create training curves
    try:
        plot_path = results_dir / f'training_curves_{timestamp}.png'
        plot_training_curves(history, str(plot_path))
        logger.info(f"Training curves saved to {plot_path}")
    except Exception as e:
        logger.warning(f"Failed to create training curves: {e}")
    
    logger.info(f"Training results saved to {results_dir}")


def evaluate_final_model(trainer, test_loader, logger):
    """Evaluate the final trained model."""
    logger.info("Evaluating final model on test set...")
    
    try:
        test_metrics = trainer.evaluate(test_loader)
        
        logger.info("Final Test Results:")
        for metric_name, value in test_metrics.items():
            logger.info(f"  {metric_name}: {value:.6f}")
        
        return test_metrics
        
    except Exception as e:
        logger.error(f"Model evaluation failed: {e}")
        return {}


def main():
    """Main training function."""
    # Parse arguments
    args = parse_arguments()
    
    # Setup
    setup_directories(args)
    set_random_seeds(args.seed)
    setup_memory_optimization({
        'max_gpu_memory_gb': 8,
        'memory_fraction': 0.85,
        'gradient_checkpointing': args.gradient_checkpointing,
        'cpu_offload': args.cpu_offload,
        'mixed_precision': args.mixed_precision
    })
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(
        name='ESM2_QLoRA_Training',
        log_file=os.path.join(args.log_dir, f'esm2_qlora_training_{timestamp}.log'),
        level=args.log_level
    )
    
    logger.info("="*80)
    logger.info("ESM2 QLORA TRAINING - ENHANCED DTA PROJECT")
    logger.info("="*80)
    logger.info(f"Arguments: {vars(args)}")
    
    try:
        # Load configurations
        configs = load_configs(args)
        logger.info("Configurations loaded successfully")
        
        # Log initial memory usage
        log_memory_usage(logger, "Initial")
        
        # Create model
        model = create_model(configs['model'], logger)
        
        # Setup data
        train_loader, val_loader, test_loader = setup_data(args, logger)
        
        # Setup trainer
        trainer = setup_trainer(model, configs, logger)
        
        # Resume training if requested
        if args.resume:
            logger.info(f"Resuming training from {args.resume}")
            trainer.load_checkpoint(args.resume)
        
        # Start training
        logger.info("Starting training...")
        start_time = time.time()
        
        history = trainer.train(train_loader, val_loader)
        
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds ({training_time/3600:.2f} hours)")
        
        # Evaluate final model
        test_metrics = evaluate_final_model(trainer, test_loader, logger)
        
        # Add test metrics to history
        if test_metrics:
            history['test_metrics'] = test_metrics
        
        # Save results
        save_training_results(history, args, configs, logger)
        
        # Final summary
        logger.info("="*80)
        logger.info("TRAINING SUMMARY")
        logger.info("="*80)
        logger.info(f"Total training time: {training_time:.2f} seconds")
        logger.info(f"Final train loss: {history['train_loss'][-1]:.6f}")
        if history['val_loss']:
            logger.info(f"Final validation loss: {history['val_loss'][-1]:.6f}")
        if test_metrics:
            logger.info("Final test metrics:")
            for metric, value in test_metrics.items():
                logger.info(f"  {metric}: {value:.6f}")
        logger.info(f"Model saved to: {args.checkpoint_dir}")
        logger.info("="*80)
        
        # Final memory usage
        log_memory_usage(logger, "Final")
        
        return 0
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        return 1
    
    finally:
        # Cleanup
        clear_gpu_cache()


if __name__ == "__main__":
    exit(main())
