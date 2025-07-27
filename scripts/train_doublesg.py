# Train DoubleSG-DTA
#!/usr/bin/env python3
"""
DoubleSG Enhanced Training Script for Enhanced DTA Project
Training the enhanced graph neural network model.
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

from models.doublesg_enhanced import DoubleSGEnhanced
from data.dataset import DTADataModule
from training.trainer import DTATrainer
from training.memory_efficient import setup_memory_optimization, clear_gpu_cache
from utils.logging_utils import setup_logger, log_memory_usage
from utils.visualization import plot_training_curves


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Enhanced DoubleSG-DTA model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration files
    parser.add_argument('--model-config', type=str, default='config/model_configs.yaml',
                       help='Path to model configuration file')
    parser.add_argument('--training-config', type=str, default='config/training_configs.yaml',
                       help='Path to training configuration file')
    
    # Data
    parser.add_argument('--processed-data', type=str, default='./data/processed/bindingdb_processed.csv',
                       help='Path to processed data file')
    
    # Model parameters
    parser.add_argument('--hidden-dim', type=int, default=128,
                       help='Hidden dimension size')
    parser.add_argument('--num-gnn-layers', type=int, default=2,
                       help='Number of GNN layers')
    parser.add_argument('--num-cnn-layers', type=int, default=3,
                       help='Number of CNN layers for protein')
    parser.add_argument('--dropout', type=float, default=0.2,
                       help='Dropout rate')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=15,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.01,
                       help='Weight decay')
    
    # Memory optimization
    parser.add_argument('--gradient-checkpointing', action='store_true', default=True,
                       help='Enable gradient checkpointing')
    parser.add_argument('--mixed-precision', action='store_true', default=True,
                       help='Enable mixed precision training')
    
    # Monitoring
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints/doublesg_enhanced',
                       help='Directory to save checkpoints')
    parser.add_argument('--log-dir', type=str, default='./logs',
                       help='Directory for logs')
    
    # System
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO', help='Logging level')
    
    return parser.parse_args()


def load_configs(args):
    """Load and merge configurations."""
    configs = {}
    
    # Model config
    if os.path.exists(args.model_config):
        with open(args.model_config, 'r') as f:
            model_configs = yaml.safe_load(f)
            configs['model'] = model_configs.get('doublesg_enhanced', {})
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
        'drug_input_dim': 78,
        'protein_input_dim': 26,
        'hidden_dim': args.hidden_dim,
        'num_gnn_layers': args.num_gnn_layers,
        'num_cnn_layers': args.num_cnn_layers,
        'dropout': args.dropout,
        'output_dim': 1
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
        'use_deepspeed': False
    })
    
    return configs


def create_model(config: dict, logger):
    """Create DoubleSG Enhanced model."""
    logger.info("Creating DoubleSG Enhanced model...")
    
    model = DoubleSGEnhanced(config)
    
    # Print model information
    total_params = model.get_num_parameters()
    logger.info(f"Model created with {total_params:,} parameters")
    
    return model


def setup_data(args, logger):
    """Setup data loaders for graph data."""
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
        'memory_fraction': 0.85,
        'gradient_checkpointing': args.gradient_checkpointing,
        'mixed_precision': args.mixed_precision
    })
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(
        name='DoubleSG_Training',
        log_file=os.path.join(args.log_dir, f'doublesg_training_{timestamp}.log'),
        level=args.log_level
    )
    
    logger.info("="*80)
    logger.info("DOUBLESG ENHANCED TRAINING - ENHANCED DTA PROJECT")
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
        
        # Train
        logger.info("Starting training...")
        start_time = time.time()
        
        history = trainer.train(train_loader, val_loader)
        
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        
        # Evaluate
        test_metrics = trainer.evaluate(test_loader)
        
        # Save results
        results_dir = Path('./results/doublesg_enhanced')
        results_dir.mkdir(parents=True, exist_ok=True)
        
        with open(results_dir / f'training_history_{timestamp}.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        with open(results_dir / f'test_metrics_{timestamp}.json', 'w') as f:
            json.dump(test_metrics, f, indent=2)
        
        # Create plots
        try:
            plot_training_curves(history, str(results_dir / f'training_curves_{timestamp}.png'))
        except Exception as e:
            logger.warning(f"Failed to create plots: {e}")
        
        logger.info("="*80)
        logger.info("TRAINING COMPLETED SUCCESSFULLY")
        logger.info("="*80)
        logger.info(f"Training time: {training_time:.2f} seconds")
        logger.info("Test metrics:")
        for metric, value in test_metrics.items():
            logger.info(f"  {metric}: {value:.6f}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        return 1
    
    finally:
        clear_gpu_cache()


if __name__ == "__main__":
    exit(main())
