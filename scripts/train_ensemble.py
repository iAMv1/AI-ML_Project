#!/usr/bin/env python3
"""
Ensemble Training Script for Enhanced DTA Project
Train ensemble model combining ESM2-LoRA, ESM2-QLoRA, and DoubleSG-Enhanced.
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
from typing import Dict, List

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.ensemble import create_ensemble
from models.esm2_lora import ESM2LoRAModel
from models.esm2_qlora import ESM2QLoRAModel
from models.doublesg_enhanced import DoubleSGEnhanced
from data.dataset import DTADataModule
from training.trainer import DTATrainer
from training.memory_efficient import setup_memory_optimization, clear_gpu_cache
from utils.logging_utils import setup_logger, log_memory_usage
from utils.visualization import plot_training_curves, create_results_dashboard


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train ensemble model for drug-target affinity prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model paths (required for ensemble)
    parser.add_argument('--esm2-lora-path', type=str, required=True,
                       help='Path to trained ESM2-LoRA model')
    parser.add_argument('--esm2-qlora-path', type=str, required=True,
                       help='Path to trained ESM2-QLoRA model')
    parser.add_argument('--doublesg-path', type=str, required=True,
                       help='Path to trained DoubleSG-Enhanced model')
    
    # Configuration files
    parser.add_argument('--model-config', type=str, default='config/model_configs.yaml',
                       help='Path to model configuration file')
    parser.add_argument('--training-config', type=str, default='config/training_configs.yaml',help='Path to training configuration file')
    # Data
    parser.add_argument('--processed-data', type=str, default='./data/processed/bindingdb_processed.csv',
                       help='Path to processed data file')
    
    # Ensemble parameters
    parser.add_argument('--ensemble-method', type=str, default='weighted_average',
                       choices=['weighted_average', 'simple_average', 'median', 'max', 'min'],
                       help='Ensemble combination method')
    parser.add_argument('--weights', nargs=3, type=float, default=[0.33, 0.33, 0.34],
                       help='Weights for [ESM2-LoRA, ESM2-QLoRA, DoubleSG] models')
    parser.add_argument('--temperature', type=float, default=1.0,
                       help='Temperature scaling for ensemble predictions')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=5,
                       help='Number of ensemble training epochs')
    parser.add_argument('--batch-size', type=int, default=4,
                       help='Training batch size (small for memory efficiency)')
    parser.add_argument('--learning-rate', type=float, default=1e-4,
                       help='Learning rate for meta-learner')
    parser.add_argument('--meta-learner', action='store_true', default=True,
                       help='Train meta-learner for stacking')
    
    # Memory optimization
    parser.add_argument('--memory-efficient', action='store_true', default=True,
                       help='Use memory-efficient ensemble training')
    parser.add_argument('--sequential-loading', action='store_true', default=True,
                       help='Load models sequentially to save memory')
    
    # Monitoring and checkpoints
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints/ensemble',
                       help='Directory to save ensemble checkpoints')
    parser.add_argument('--log-dir', type=str, default='./logs',
                       help='Directory for logs')
    parser.add_argument('--results-dir', type=str, default='./results/ensemble',
                       help='Directory for results')
    
    # Analysis
    parser.add_argument('--analyze-models', action='store_true', default=True,
                       help='Perform individual model analysis')
    parser.add_argument('--create-dashboard', action='store_true', default=True,
                       help='Create interactive results dashboard')
    
    # System
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO', help='Logging level')
    
    return parser.parse_args()


def validate_model_paths(args, logger):
    """Validate that all required model paths exist."""
    model_paths = {
        'ESM2-LoRA': args.esm2_lora_path,
        'ESM2-QLoRA': args.esm2_qlora_path,
        'DoubleSG-Enhanced': args.doublesg_path
    }
    
    missing_models = []
    for model_name, path in model_paths.items():
        if not os.path.exists(path):
            missing_models.append(f"{model_name}: {path}")
    
    if missing_models:
        logger.error("Missing required model files:")
        for missing in missing_models:
            logger.error(f"  {missing}")
        return False
    
    logger.info("All required model files found:")
    for model_name, path in model_paths.items():
        logger.info(f"  {model_name}: {path}")
    
    return True


def load_configs(args):
    """Load configuration files."""
    configs = {}
    
    # Load model configs
    if os.path.exists(args.model_config):
        with open(args.model_config, 'r') as f:
            model_configs = yaml.safe_load(f)
            configs['models'] = {
                'esm2_lora': model_configs.get('esm2_lora', {}),
                'esm2_qlora': model_configs.get('esm2_qlora', {}),
                'doublesg_enhanced': model_configs.get('doublesg_enhanced', {})
            }
    else:
        configs['models'] = {}
    
    # Load training config
    if os.path.exists(args.training_config):
        with open(args.training_config, 'r') as f:
            configs['training'] = yaml.safe_load(f).get('training', {})
    else:
        configs['training'] = {}
    
    # Ensemble config
    configs['ensemble'] = {
        'voting_type': args.ensemble_method,
        'weights': args.weights,
        'temperature': args.temperature,
        'max_memory_gb': 6  # Leave 2GB buffer for 8GB VRAM
    }
    
    # Training config updates
    configs['training'].update({
        'max_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'checkpoint_dir': args.checkpoint_dir,
        'log_dir': args.log_dir
    })
    
    return configs


def setup_directories(args):
    """Create necessary directories."""
    directories = [
        args.checkpoint_dir,
        args.log_dir,
        args.results_dir,
        os.path.join(args.results_dir, 'analysis'),
        os.path.join(args.results_dir, 'plots')
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def create_model_configs(args, configs):
    """Create model configuration dictionaries."""
    model_configs = {
        'esm2_lora': {
            'model_path': args.esm2_lora_path,
            'config_path': None  # Will be inferred from checkpoint
        },
        'esm2_qlora': {
            'model_path': args.esm2_qlora_path,
            'config_path': None
        },
        'doublesg_enhanced': {
            'model_path': args.doublesg_path,
            'config_path': None
        }
    }
    
    return model_configs


def setup_data(args, logger):
    """Setup data loaders."""
    logger.info("Setting up data loaders...")
    
    data_config = {
        'batch_size': args.batch_size,
        'num_workers': 2,  # Reduced for memory efficiency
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


def create_ensemble_model(model_configs, ensemble_config, logger):
    """Create ensemble model."""
    logger.info("Creating ensemble model...")
    
    # Create individual model configs for ensemble
    individual_configs = {
        'esm2_lora': model_configs['esm2_lora'],
        'esm2_qlora': model_configs['esm2_qlora'], 
        'doublesg_enhanced': model_configs['doublesg_enhanced']
    }
    
    ensemble = create_ensemble(individual_configs, ensemble_config)
    
    logger.info(f"Ensemble created with {len(ensemble.models)} models")
    logger.info(f"Ensemble method: {ensemble_config['voting_type']}")
    logger.info(f"Model weights: {ensemble_config['weights']}")
    
    return ensemble


def train_ensemble(ensemble, train_loader, val_loader, config, logger):
    """Train the ensemble model."""
    logger.info("Starting ensemble training...")
    
    if config.get('meta_learner', True):
        logger.info("Training with meta-learner (stacking approach)")
        ensemble.train_ensemble(train_loader, val_loader, config)
    else:
        logger.info("Using fixed ensemble weights (no training)")
    
    return ensemble


def evaluate_ensemble(ensemble, test_loader, logger):
    """Evaluate ensemble performance."""
    logger.info("Evaluating ensemble on test set...")
    
    # Get ensemble predictions
    all_predictions = []
    all_targets = []
    individual_predictions = {}
    
    ensemble_start_time = time.time()
    
    for batch in test_loader:
        # Move batch data
        drug_data = batch['drug_data']
        protein_sequences = batch['protein_sequences']
        protein_data = batch['protein_data']
        targets = batch['affinities']
        
        # Get ensemble prediction
        ensemble_pred = ensemble.predict_ensemble(
            drug_data, protein_sequences, return_individual=True
        )
        
        if isinstance(ensemble_pred, dict):
            all_predictions.extend(ensemble_pred['ensemble'].cpu().numpy())
            
            # Store individual predictions
            for model_name, preds in ensemble_pred['individual'].items():
                if model_name not in individual_predictions:
                    individual_predictions[model_name] = []
                individual_predictions[model_name].extend(preds.cpu().numpy())
        else:
            all_predictions.extend(ensemble_pred.cpu().numpy())
        
        all_targets.extend(targets.numpy())
    
    ensemble_time = time.time() - ensemble_start_time
    
    # Calculate metrics
    from training.metrics import DTAMetrics
    metrics_calculator = DTAMetrics()
    
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    
    ensemble_metrics = metrics_calculator.calculate_all_metrics(
        all_targets, all_predictions
    )
    
    # Calculate individual model metrics
    individual_metrics = {}
    for model_name, preds in individual_predictions.items():
        preds = np.array(preds)
        if len(preds) == len(all_targets):
            individual_metrics[model_name] = metrics_calculator.calculate_all_metrics(
                all_targets, preds
            )
    
    logger.info("Ensemble Evaluation Results:")
    logger.info(f"  Evaluation time: {ensemble_time:.2f} seconds")
    logger.info(f"  Test samples: {len(all_targets)}")
    logger.info(f"  Ensemble RMSE: {ensemble_metrics.get('rmse', 0):.4f}")
    logger.info(f"  Ensemble R²: {ensemble_metrics.get('r2', 0):.4f}")
    logger.info(f"  Ensemble Correlation: {ensemble_metrics.get('pearson_r', 0):.4f}")
    
    return {
        'ensemble_metrics': ensemble_metrics,
        'individual_metrics': individual_metrics,
        'predictions': all_predictions,
        'targets': all_targets,
        'evaluation_time': ensemble_time
    }


def analyze_model_agreement(individual_predictions, targets, logger):
    """Analyze agreement between individual models."""
    logger.info("Analyzing model agreement...")
    
    model_names = list(individual_predictions.keys())
    
    # Calculate pairwise correlations
    correlations = {}
    for i, model1 in enumerate(model_names):
        for j, model2 in enumerate(model_names[i+1:], i+1):
            pred1 = individual_predictions[model1]
            pred2 = individual_predictions[model2]
            
            correlation = np.corrcoef(pred1, pred2)[0, 1]
            correlations[f"{model1}_vs_{model2}"] = correlation
    
    # Calculate prediction variance for each sample
    prediction_matrix = np.array([individual_predictions[name] for name in model_names])
    sample_variances = np.var(prediction_matrix, axis=0)
    
    agreement_analysis = {
        'pairwise_correlations': correlations,
        'mean_correlation': np.mean(list(correlations.values())),
        'mean_prediction_variance': np.mean(sample_variances),
        'high_disagreement_samples': np.sum(sample_variances > np.percentile(sample_variances, 90)),
        'low_disagreement_samples': np.sum(sample_variances < np.percentile(sample_variances, 10))
    }
    
    logger.info("Model Agreement Analysis:")
    logger.info(f"  Mean pairwise correlation: {agreement_analysis['mean_correlation']:.4f}")
    logger.info(f"  Mean prediction variance: {agreement_analysis['mean_prediction_variance']:.4f}")
    logger.info(f"  High disagreement samples: {agreement_analysis['high_disagreement_samples']}")
    
    return agreement_analysis


def save_ensemble_results(results, args, configs, logger):
    """Save ensemble training and evaluation results."""
    logger.info("Saving ensemble results...")
    
    results_dir = Path(args.results_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save evaluation metrics
    metrics_path = results_dir / f'ensemble_metrics_{timestamp}.json'
    with open(metrics_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            elif isinstance(value, dict):
                serializable_results[key] = {}
                for k, v in value.items():
                    if isinstance(v, np.ndarray):
                        serializable_results[key][k] = v.tolist()
                    elif isinstance(v, (np.float32, np.float64)):
                        serializable_results[key][k] = float(v)
                    else:
                        serializable_results[key][k] = v
            else:
                serializable_results[key] = value
        
        json.dump(serializable_results, f, indent=2)
    
    # Save configuration
    config_path = results_dir / f'ensemble_config_{timestamp}.json'
    with open(config_path, 'w') as f:
        json.dump({
            'args': vars(args),
            'configs': configs
        }, f, indent=2)
    
    # Create comparison plots
    try:
        import matplotlib.pyplot as plt
        
        # Model comparison plot
        individual_metrics = results['individual_metrics']
        ensemble_metrics = results['ensemble_metrics']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Ensemble Model Comparison', fontsize=16, fontweight='bold')
        
        # RMSE comparison
        model_names = list(individual_metrics.keys()) + ['Ensemble']
        rmse_values = [individual_metrics[name].get('rmse', 0) for name in individual_metrics.keys()]
        rmse_values.append(ensemble_metrics.get('rmse', 0))
        
        axes[0, 0].bar(model_names, rmse_values)
        axes[0, 0].set_title('RMSE Comparison')
        axes[0, 0].set_ylabel('RMSE')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # R² comparison
        r2_values = [individual_metrics[name].get('r2', 0) for name in individual_metrics.keys()]
        r2_values.append(ensemble_metrics.get('r2', 0))
        
        axes[0, 1].bar(model_names, r2_values)
        axes[0, 1].set_title('R² Score Comparison')
        axes[0, 1].set_ylabel('R² Score')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Predictions vs Actual
        axes[1, 0].scatter(results['targets'], results['predictions'], alpha=0.6)
        axes[1, 0].plot([results['targets'].min(), results['targets'].max()], 
                       [results['targets'].min(), results['targets'].max()], 'r--')
        axes[1, 0].set_xlabel('Actual')
        axes[1, 0].set_ylabel('Predicted')
        axes[1, 0].set_title('Ensemble Predictions vs Actual')
        
        # Residuals
        residuals = results['predictions'] - results['targets']
        axes[1, 1].hist(residuals, bins=50, alpha=0.7)
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Residuals Distribution')
        
        plt.tight_layout()
        plot_path = results_dir / 'plots' / f'ensemble_comparison_{timestamp}.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Comparison plots saved to {plot_path}")
        
    except Exception as e:
        logger.warning(f"Failed to create comparison plots: {e}")
    
    logger.info(f"Ensemble results saved to {results_dir}")


def create_interactive_dashboard(results, args, logger):
    """Create interactive results dashboard."""
    if not args.create_dashboard:
        return
    
    logger.info("Creating interactive dashboard...")
    
    try:
        dashboard_data = {
            'model_metrics': results['individual_metrics'],
            'ensemble_metrics': results['ensemble_metrics'],
            'predictions': results['predictions'].tolist(),
            'actual': results['targets'].tolist()
        }
        
        dashboard_path = Path(args.results_dir) / 'ensemble_dashboard.html'
        dashboard = create_results_dashboard(dashboard_data, str(dashboard_path))
        
        logger.info(f"Interactive dashboard saved to {dashboard_path}")
        
    except Exception as e:
        logger.warning(f"Failed to create dashboard: {e}")


def main():
    """Main ensemble training function."""
    # Parse arguments
    args = parse_arguments()
    
    # Setup
    setup_directories(args)
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    setup_memory_optimization({
        'max_gpu_memory_gb': 6,  # Conservative for ensemble
        'memory_fraction': 0.75,
        'gradient_checkpointing': True,
        'mixed_precision': True
    })
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(
        name='EnsembleTraining',
        log_file=os.path.join(args.log_dir, f'ensemble_training_{timestamp}.log'),
        level=args.log_level
    )
    
    logger.info("="*80)
    logger.info("ENSEMBLE TRAINING - ENHANCED DTA PROJECT")
    logger.info("="*80)
    logger.info(f"Arguments: {vars(args)}")
    
    try:
        # Validate model paths
        if not validate_model_paths(args, logger):
            return 1
        
        # Load configurations
        configs = load_configs(args)
        
        # Setup data
        train_loader, val_loader, test_loader = setup_data(args, logger)
        
        # Create model configurations
        model_configs = create_model_configs(args, configs)
        
        # Create ensemble
        ensemble = create_ensemble_model(model_configs, configs['ensemble'], logger)
        
        # Log initial memory usage
        log_memory_usage(logger, "After ensemble creation")
        
        # Train ensemble (if meta-learner is enabled)
        if args.meta_learner:
            ensemble = train_ensemble(ensemble, train_loader, val_loader, configs['training'], logger)
        
        # Evaluate ensemble
        logger.info("Starting comprehensive evaluation...")
        evaluation_start = time.time()
        
        results = evaluate_ensemble(ensemble, test_loader, logger)
        
        evaluation_time = time.time() - evaluation_start
        logger.info(f"Evaluation completed in {evaluation_time:.2f} seconds")
        
        # Analyze model agreement
        if results['individual_metrics']:
            agreement_analysis = analyze_model_agreement(
                {name: results['individual_metrics'][name] for name in results['individual_metrics']},
                results['targets'],
                logger
            )
            results['agreement_analysis'] = agreement_analysis
        
        # Save ensemble model
        ensemble_save_path = os.path.join(args.checkpoint_dir, f'ensemble_model_{timestamp}')
        ensemble.save_ensemble(ensemble_save_path)
        logger.info(f"Ensemble model saved to {ensemble_save_path}")
        
        # Save results
        save_ensemble_results(results, args, configs, logger)
        
        # Create dashboard
        create_interactive_dashboard(results, args, logger)
        
        # Final summary
        logger.info("="*80)
        logger.info("ENSEMBLE TRAINING COMPLETED SUCCESSFULLY")
        logger.info("="*80)
        logger.info(f"Ensemble RMSE: {results['ensemble_metrics'].get('rmse', 0):.4f}")
        logger.info(f"Ensemble R²: {results['ensemble_metrics'].get('r2', 0):.4f}")
        logger.info(f"Ensemble Correlation: {results['ensemble_metrics'].get('pearson_r', 0):.4f}")
        
        # Compare with individual models
        logger.info("\nIndividual Model Performance:")
        for model_name, metrics in results['individual_metrics'].items():
            logger.info(f"  {model_name}:")
            logger.info(f"    RMSE: {metrics.get('rmse', 0):.4f}")
            logger.info(f"    R²: {metrics.get('r2', 0):.4f}")
            logger.info(f"    Correlation: {metrics.get('pearson_r', 0):.4f}")
        
        logger.info(f"\nResults saved to: {args.results_dir}")
        logger.info(f"Model saved to: {ensemble_save_path}")
        logger.info("="*80)
        
        return 0
        
    except Exception as e:
        logger.error(f"Ensemble training failed: {e}", exc_info=True)
        return 1
    
    finally:
        clear_gpu_cache()


if __name__ == "__main__":
    exit(main())
