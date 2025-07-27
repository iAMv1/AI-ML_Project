# Train ESM2-LoRA
#!/usr/bin/env python3
"""
ESM2 LoRA Training Script for Enhanced DTA Project
Standard LoRA training without quantization for comparison.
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

from models.esm2_lora import ESM2LoRAModel
from data.dataset import DTADataModule
from training.trainer import DTATrainer
from training.memory_efficient import setup_memory_optimization, clear_gpu_cache
from utils.logging_utils import setup_logger, log_memory_usage
from utils.visualization import plot_training_curves


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train ESM2 with LoRA for drug-target affinity prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model configuration
    parser.add_argument('--model-config', type=str, default='config/model_configs.yaml',
                       help='Path to model configuration file')
    parser.add_argument('--training-config', type=str, default='config/training_configs.yaml',
                       help='Path to training configuration file')
    
    # Data
    parser.add_argument('--processed-data', type=str, default='./data/processed/bindingdb_processed.csv',
                       help='Path to processed data file')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=6,
                       help='Training batch size (larger than QLoRA due to no quantization)')
    parser.add_argument('--learning-rate', type=float, default=2e-4,
                       help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.01,
                       help='Weight decay')
    
    # LoRA parameters
    parser.add_argument('--lora-r', type=int, default=8,
                       help='LoRA rank parameter')
    parser.add_argument('--lora-alpha', type=int, default=16,
                       help='LoRA alpha parameter')
    parser.add_argument('--lora-dropout', type=float, default=0.1,
                       help='LoRA dropout rate')
    
    # Memory optimization
    parser.add_argument('--gradient-checkpointing', action='store_true', default=True,
                       help='Enable gradient checkpointing')
    parser.add_argument('--mixed-precision', action='store_true', default=True,
                       help='Enable mixed precision training')
    
    # Monitoring
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints/esm2_lora',
                       help='Directory to save checkpoints')
    parser.add_argument('--log-dir', type=str, default='./logs',
                       help='Directory for logs')
    
    # System
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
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
            configs['model'] = model_configs.get('esm2_lora', {})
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
        'r': args.lora_r,
        'lora_alpha': args.lora_alpha,
        'lora_dropout': args.lora_dropout,
        'target_modules': ['query', 'value'],
        'bias': 'none'
    })
    
    configs['training'].update({
        'max_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'gradient_checkpointing': args.gradient_checkpointing,
        'mixed_precision': args.mixed_precision,
        'checkpoint_dir': args.checkpoint_dir,
        'log_dir': args.log_dir,
        'use_deepspeed': False  # Standard training without DeepSpeed
    })
    
    return configs


def create_model(config: dict, logger):
    """Create ESM2 LoRA model."""
    logger.info("Creating ESM2 LoRA model...")
    
    model = ESM2LoRAModel(config)
    
    # Print model information
    model.print_model_info()
    
    return model


def setup_data(args, logger):
    """Setup data loaders."""
    logger.info("Setting up data loaders...")
    
    data_config = {
        'batch_size': args.batch_size,
        'num_workers': 4,
        'train_split': 0.8,
        'val_split': 0.1,
        'test_split': 0.1,
        'max_protein_length': 1000,
        'max_smiles_length': 100,
        'cache_dir': './data/cache'
    }
    
    data_module = DTADataModule(args.processed_data, data_config)
    train_loader, val_loader, test_loader = data_module.get_dataloaders()
    
    logger.info(f"Data loaders created:")
    logger.info(f"  Training batches: {len(train_loader)}")
    logger.info(f"  Validation batches: {len(val_loader)}")
    logger.info(f"  Test batches: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader


def main():
    """Main training function."""
    args = parse_arguments()
    
    # Setup
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    setup_memory_optimization({
        'max_gpu_memory_gb': 8,
        'memory_fraction': 0.8,
        'gradient_checkpointing': args.gradient_checkpointing,
        'mixed_precision': args.mixed_precision
    })
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(
        name='ESM2_LoRA_Training',
        log_file=os.path.join(args.log_dir, f'esm2_lora_training_{timestamp}.log'),
        level=args.log_level
    )
    
    logger.info("="*80)
    logger.info("ESM2 LORA TRAINING - ENHANCED DTA PROJECT")
    logger.info("="*80)
    
    try:
        # Load configurations
        configs = load_configs(args)
        
        # Create model
        model = create_model(configs['model'], logger)
        
        # Setup data
        train_loader, val_loader, test_loader = setup_data(args, logger)
        
        # Setup trainer
        trainer = DTATrainer(model, configs['training'])
        
        # Resume if requested
        if args.resume:
            trainer.load_checkpoint(args.resume)
        
        # Train
        logger.info("Starting training...")
        start_time = time.time()
        
        history = trainer.train(train_loader, val_loader)
        
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        
        # Evaluate
        test_metrics = trainer.evaluate(test_loader)
        
        # Save results
        results_dir = Path('./results/esm2_lora')
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Save history
        with open(results_dir / f'training_history_{timestamp}.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        # Create plots
        plot_training_curves(history, str(results_dir / f'training_curves_{timestamp}.png'))
        
        logger.info("="*80)
        logger.info("TRAINING COMPLETED SUCCESSFULLY")
        logger.info("="*80)
        
        return 0
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())
