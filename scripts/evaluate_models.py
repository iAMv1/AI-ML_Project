# Model evaluation
#!/usr/bin/env python3
"""
Model Evaluation Script for Enhanced DTA Project
Comprehensive evaluation and comparison of trained models.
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
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from inference.predictor import DTAPredictor
from inference.ensemble_predictor import EnsembleDTAPredictor
from data.dataset import DTADataModule
from training.metrics import DTAMetrics
from utils.logging_utils import setup_logger, log_memory_usage
from utils.visualization import (
    plot_predictions_vs_actual, 
    plot_training_curves,
    create_results_dashboard
)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained DTA prediction models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model paths
    parser.add_argument('--model-paths', nargs='+', required=True,
                       help='Paths to trained model checkpoints')
    parser.add_argument('--model-names', nargs='+',
                       help='Names for models (if not provided, inferred from paths)')
    parser.add_argument('--ensemble-config', type=str,
                       help='Path to ensemble configuration file')
    
    # Data
    parser.add_argument('--test-data', type=str, default='./data/processed/bindingdb_processed.csv',
                       help='Path to test data file')
    parser.add_argument('--data-split', type=str, default='test',
                       choices=['train', 'val', 'test', 'all'],
                       help='Which data split to evaluate on')
    
    # Evaluation parameters
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for evaluation')
    parser.add_argument('--max-samples', type=int,
                       help='Maximum number of samples to evaluate (for testing)')
    
    # Analysis options
    parser.add_argument('--detailed-analysis', action='store_true', default=True,
                       help='Perform detailed statistical analysis')
    parser.add_argument('--error-analysis', action='store_true', default=True,
                       help='Perform error analysis by molecular properties')
    parser.add_argument('--cross-validation', action='store_true',
                       help='Perform k-fold cross-validation analysis')
    parser.add_argument('--bootstrap-ci', action='store_true',
                       help='Calculate bootstrap confidence intervals')
    parser.add_argument('--n-bootstrap', type=int, default=1000,
                       help='Number of bootstrap samples')
    
    # Output options
    parser.add_argument('--output-dir', type=str, default='./results/evaluation',
                       help='Output directory for evaluation results')
    parser.add_argument('--save-predictions', action='store_true', default=True,
                       help='Save individual predictions to CSV')
    parser.add_argument('--create-plots', action='store_true', default=True,
                       help='Create evaluation plots')
    parser.add_argument('--create-dashboard', action='store_true', default=True,
                       help='Create interactive dashboard')
    parser.add_argument('--create-report', action='store_true', default=True,
                       help='Create comprehensive evaluation report')
    
    # System
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda'], 
                       help='Device to use for evaluation')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loader workers')
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO', help='Logging level')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    return parser.parse_args()


def setup_device(device_arg: str) -> torch.device:
    """Setup computation device."""
    if device_arg == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_arg)
    
    return device


def setup_directories(output_dir: str):
    """Create necessary directories."""
    directories = [
        output_dir,
        os.path.join(output_dir, 'plots'),
        os.path.join(output_dir, 'predictions'),
        os.path.join(output_dir, 'analysis'),
        './logs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def load_models(model_paths: List[str], model_names: Optional[List[str]], 
               device: torch.device, logger) -> Dict[str, DTAPredictor]:
    """Load all models for evaluation."""
    logger.info(f"Loading {len(model_paths)} models...")
    
    if model_names is None:
        model_names = [Path(path).stem for path in model_paths]
    elif len(model_names) != len(model_paths):
        raise ValueError("Number of model names must match number of model paths")
    
    models = {}
    
    for path, name in zip(model_paths, model_names):
        logger.info(f"Loading model: {name} from {path}")
        
        try:
            predictor = DTAPredictor(path, device=device)
            predictor.load_model()
            models[name] = predictor
            
            logger.info(f"Successfully loaded {name}")
            
        except Exception as e:
            logger.error(f"Failed to load model {name}: {e}")
            continue
    
    logger.info(f"Successfully loaded {len(models)} models")
    return models


def setup_data(args, logger):
    """Setup data for evaluation."""
    logger.info("Setting up evaluation data...")
    
    data_config = {
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'train_split': 0.8,
        'val_split': 0.1,
        'test_split': 0.1,
        'max_protein_length': 1000,
        'max_smiles_length': 100,
        'cache_dir': './data/cache'
    }
    
    data_module = DTADataModule(args.test_data, data_config)
    train_loader, val_loader, test_loader = data_module.get_dataloaders()
    
    # Select appropriate data loader
    data_loaders = {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader,
        'all': [train_loader, val_loader, test_loader]
    }
    
    selected_loader = data_loaders[args.data_split]
    
    if args.data_split == 'all':
        # Combine all data loaders
        combined_data = []
        for loader in selected_loader:
            for batch in loader:
                combined_data.extend(zip(
                    batch['smiles'],
                    batch['protein_sequences'], 
                    batch['affinities'].numpy()
                ))
        
        # Sample if max_samples is specified
        if args.max_samples and len(combined_data) > args.max_samples:
            np.random.shuffle(combined_data)
            combined_data = combined_data[:args.max_samples]
        
        logger.info(f"Combined evaluation data: {len(combined_data)} samples")
        return combined_data, 'combined'
    else:
        # Count samples in loader
        total_samples = len(selected_loader.dataset)
        if args.max_samples and total_samples > args.max_samples:
            logger.info(f"Will evaluate on {args.max_samples} samples out of {total_samples}")
        else:
            logger.info(f"Will evaluate on all {total_samples} samples")
        
        return selected_loader, args.data_split


def evaluate_single_model(model: DTAPredictor, data_loader, max_samples: Optional[int], 
                         model_name: str, logger) -> Dict:
    """Evaluate a single model."""
    logger.info(f"Evaluating model: {model_name}")
    
    start_time = time.time()
    predictions = []
    targets = []
    smiles_list = []
    protein_sequences = []
    
    sample_count = 0
    
    if isinstance(data_loader, list):
        # Handle combined data format
        for smiles, protein_seq, target in data_loader:
            if max_samples and sample_count >= max_samples:
                break
            
            result = model.predict_single(smiles, protein_seq)
            
            if result['affinity'] is not None:
                predictions.append(result['affinity'])
                targets.append(target)
                smiles_list.append(smiles)
                protein_sequences.append(protein_seq)
            
            sample_count += 1
            
            if sample_count % 100 == 0:
                logger.info(f"  Processed {sample_count} samples...")
    
    else:
        # Handle DataLoader format
        for batch in data_loader:
            if max_samples and sample_count >= max_samples:
                break
            
            batch_pairs = list(zip(batch['smiles'], batch['protein_sequences']))
            batch_targets = batch['affinities'].numpy()
            
            batch_results = model.predict_batch(batch_pairs)
            
            for result, target in zip(batch_results, batch_targets):
                if result['affinity'] is not None:
                    predictions.append(result['affinity'])
                    targets.append(target)
                    smiles_list.append(result['smiles'])
                    protein_sequences.append(result['protein_sequence'])
            
            sample_count += len(batch_pairs)
    
    evaluation_time = time.time() - start_time
    
    # Calculate metrics
    if not predictions:
        logger.error(f"No valid predictions for model {model_name}")
        return {}
    
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    metrics_calculator = DTAMetrics()
    metrics = metrics_calculator.calculate_all_metrics(targets, predictions)
    
    # Add performance stats
    perf_stats = model.get_performance_stats()
    
    result = {
        'model_name': model_name,
        'predictions': predictions,
        'targets': targets,
        'smiles': smiles_list,
        'protein_sequences': protein_sequences,
        'metrics': metrics,
        'performance_stats': perf_stats,
        'evaluation_time': evaluation_time,
        'num_predictions': len(predictions)
    }
    
    logger.info(f"Model {model_name} evaluation completed:")
    logger.info(f"  Samples: {len(predictions)}")
    logger.info(f"  RMSE: {metrics.get('rmse', 0):.4f}")
    logger.info(f"  R²: {metrics.get('r2', 0):.4f}")
    logger.info(f"  Correlation: {metrics.get('pearson_r', 0):.4f}")
    logger.info(f"  Time: {evaluation_time:.2f}s")
    
    return result


def perform_error_analysis(results: Dict, logger):
    """Perform detailed error analysis."""
    logger.info("Performing error analysis...")
    
    error_analysis = {}
    
    for model_name, result in results.items():
        if not result or 'predictions' not in result:
            continue
        
        predictions = result['predictions']
        targets = result['targets']
        smiles_list = result.get('smiles', [])
        
        # Calculate residuals
        residuals = predictions - targets
        abs_residuals = np.abs(residuals)
        
        # Error statistics
        error_stats = {
            'mean_error': float(np.mean(residuals)),
            'mean_absolute_error': float(np.mean(abs_residuals)),
            'std_error': float(np.std(residuals)),
            'median_absolute_error': float(np.median(abs_residuals)),
            'max_error': float(np.max(abs_residuals)),
            'error_percentiles': {
                '50': float(np.percentile(abs_residuals, 50)),
                '90': float(np.percentile(abs_residuals, 90)),
                '95': float(np.percentile(abs_residuals, 95)),
                '99': float(np.percentile(abs_residuals, 99))
            }
        }
        
        # Analyze errors by affinity ranges
        affinity_ranges = [(0, 5), (5, 7), (7, 9), (9, 12), (12, 15)]
        range_analysis = {}
        
        for low, high in affinity_ranges:
            mask = (targets >= low) & (targets < high)
            if np.sum(mask) > 10:  # Only analyze if enough samples
                range_residuals = abs_residuals[mask]
                range_analysis[f'{low}-{high}'] = {
                    'count': int(np.sum(mask)),
                    'mean_absolute_error': float(np.mean(range_residuals)),
                    'std_error': float(np.std(range_residuals))
                }
        
        # Molecular property analysis (if SMILES available)
        molecular_analysis = {}
        if smiles_list:
            try:
                from utils.molecular import calculate_molecular_properties
                
                # Sample subset for molecular analysis
                sample_size = min(1000, len(smiles_list))
                sample_indices = np.random.choice(len(smiles_list), sample_size, replace=False)
                
                mw_errors = []
                logp_errors = []
                
                for idx in sample_indices:
                    try:
                        props = calculate_molecular_properties(smiles_list[idx])
                        mw_errors.append((props['molecular_weight'], abs_residuals[idx]))
                        logp_errors.append((props['logp'], abs_residuals[idx]))
                    except:
                        continue
                
                if mw_errors:
                    mw_values, mw_errs = zip(*mw_errors)
                    molecular_analysis['molecular_weight_correlation'] = float(
                        np.corrcoef(mw_values, mw_errs)[0, 1]
                    )
                
                if logp_errors:
                    logp_values, logp_errs = zip(*logp_errors)
                    molecular_analysis['logp_correlation'] = float(
                        np.corrcoef(logp_values, logp_errs)[0, 1]
                    )
                    
            except Exception as e:
                logger.warning(f"Molecular analysis failed for {model_name}: {e}")
        
        error_analysis[model_name] = {
            'error_statistics': error_stats,
            'affinity_range_analysis': range_analysis,
            'molecular_analysis': molecular_analysis
        }
    
    return error_analysis


def calculate_bootstrap_ci(targets: np.ndarray, predictions: np.ndarray, 
                          n_bootstrap: int = 1000, alpha: float = 0.05) -> Dict:
    """Calculate bootstrap confidence intervals for metrics."""
    from training.metrics import calculate_mse, calculate_pearson_correlation
    
    n_samples = len(targets)
    bootstrap_metrics = {
        'mse': [],
        'correlation': []
    }
    
    for _ in range(n_bootstrap):
        # Bootstrap sample
        indices = np.random.choice(n_samples, n_samples, replace=True)
        boot_targets = targets[indices]
        boot_predictions = predictions[indices]
        
        # Calculate metrics
        mse = calculate_mse(boot_targets, boot_predictions)
        corr, _ = calculate_pearson_correlation(boot_targets, boot_predictions)
        
        bootstrap_metrics['mse'].append(mse)
        bootstrap_metrics['correlation'].append(corr)
    
    # Calculate confidence intervals
    ci_lower = alpha / 2
    ci_upper = 1 - alpha / 2
    
    confidence_intervals = {}
    for metric_name, values in bootstrap_metrics.items():
        values = np.array(values)
        ci = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'ci_lower': float(np.percentile(values, ci_lower * 100)),
            'ci_upper': float(np.percentile(values, ci_upper * 100))
        }
        confidence_intervals[metric_name] = ci
    
    return confidence_intervals


def save_evaluation_results(results: Dict, error_analysis: Dict, args, logger):
    """Save comprehensive evaluation results."""
    logger.info("Saving evaluation results...")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save individual predictions
    if args.save_predictions:
        for model_name, result in results.items():
            if not result or 'predictions' not in result:
                continue
            
            # Create DataFrame
            df = pd.DataFrame({
                'SMILES': result.get('smiles', [''] * len(result['predictions'])),
                'Protein_Sequence': [seq[:50] + '...' if len(seq) > 50 else seq 
                                   for seq in result.get('protein_sequences', [''] * len(result['predictions']))],
                'Actual_Affinity': result['targets'],
                'Predicted_Affinity': result['predictions'],
                'Absolute_Error': np.abs(result['predictions'] - result['targets'])
            })
            
            pred_path = Path(args.output_dir) / 'predictions' / f'{model_name}_predictions_{timestamp}.csv'
            df.to_csv(pred_path, index=False)
            logger.info(f"Predictions saved: {pred_path}")
    
    # Save metrics summary
    metrics_summary = {}
    for model_name, result in results.items():
        if result and 'metrics' in result:
            metrics_summary[model_name] = result['metrics']
    
    metrics_path = Path(args.output_dir) / f'evaluation_metrics_{timestamp}.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics_summary, f, indent=2)
    
    # Save error analysis
    if error_analysis:
        error_path = Path(args.output_dir) / 'analysis' / f'error_analysis_{timestamp}.json'
        with open(error_path, 'w') as f:
            json.dump(error_analysis, f, indent=2)
    
    # Save configuration
    config_path = Path(args.output_dir) / f'evaluation_config_{timestamp}.json'
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    logger.info(f"Evaluation results saved to {args.output_dir}")


def create_evaluation_plots(results: Dict, args, logger):
    """Create evaluation plots."""
    if not args.create_plots:
        return
    
    logger.info("Creating evaluation plots...")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plots_dir = Path(args.output_dir) / 'plots'
    
    try:
        import matplotlib.pyplot as plt
        
        # Model comparison plot
        model_names = []
        rmse_values = []
        r2_values = []
        corr_values = []
        
        for model_name, result in results.items():
            if result and 'metrics' in result:
                model_names.append(model_name)
                rmse_values.append(result['metrics'].get('rmse', 0))
                r2_values.append(result['metrics'].get('r2', 0))
                corr_values.append(result['metrics'].get('pearson_r', 0))
        
        if model_names:
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            fig.suptitle('Model Comparison', fontsize=16, fontweight='bold')
            
            # RMSE
            axes[0].bar(model_names, rmse_values)
            axes[0].set_title('Root Mean Square Error')
            axes[0].set_ylabel('RMSE')
            axes[0].tick_params(axis='x', rotation=45)
            
            # R²
            axes[1].bar(model_names, r2_values, color='green')
            axes[1].set_title('R² Score')
            axes[1].set_ylabel('R²')
            axes[1].tick_params(axis='x', rotation=45)
            
            # Correlation
            axes[2].bar(model_names, corr_values, color='red')
            axes[2].set_title('Pearson Correlation')
            axes[2].set_ylabel('Correlation')
            axes[2].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.savefig(plots_dir / f'model_comparison_{timestamp}.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
        
        # Individual prediction plots
        for model_name, result in results.items():
            if result and 'predictions' in result:
                plot_predictions_vs_actual(
                    result['targets'],
                    result['predictions'],
                    model_name,
                    str(plots_dir / f'{model_name}_predictions_{timestamp}.png')
                )
        
        logger.info(f"Evaluation plots saved to {plots_dir}")
        
    except Exception as e:
        logger.warning(f"Failed to create evaluation plots: {e}")


def create_evaluation_dashboard(results: Dict, args, logger):
    """Create interactive evaluation dashboard."""
    if not args.create_dashboard:
        return
    
    logger.info("Creating interactive evaluation dashboard...")
    
    try:
        # Prepare dashboard data
        dashboard_data = {
            'model_metrics': {},
            'predictions': [],
            'actual': []
        }
        
        # Get metrics for each model
        for model_name, result in results.items():
            if result and 'metrics' in result:
                dashboard_data['model_metrics'][model_name] = result['metrics']
        
        # Use the first model's data for scatter plots
        first_result = next(iter([r for r in results.values() if r and 'predictions' in r]), None)
        if first_result:
            dashboard_data['predictions'] = first_result['predictions'].tolist()
            dashboard_data['actual'] = first_result['targets'].tolist()
        
        # Create dashboard
        dashboard_path = Path(args.output_dir) / 'evaluation_dashboard.html'
        create_results_dashboard(dashboard_data, str(dashboard_path))
        
        logger.info(f"Interactive dashboard saved to {dashboard_path}")
        
    except Exception as e:
        logger.warning(f"Failed to create dashboard: {e}")


def generate_evaluation_report(results: Dict, error_analysis: Dict, args, logger):
    """Generate comprehensive evaluation report."""
    if not args.create_report:
        return
    
    logger.info("Generating evaluation report...")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(args.output_dir) / f'evaluation_report_{timestamp}.md'
    
    try:
        with open(report_path, 'w') as f:
            f.write("# Enhanced DTA Model Evaluation Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**Data Split:** {args.data_split}\n\n")
            
            # Model summary
            f.write("## Model Summary\n\n")
            f.write("| Model | Samples | RMSE | R² | Correlation | MAE |\n")
            f.write("|-------|---------|------|----|-----------|----- |\n")
            
            for model_name, result in results.items():
                if result and 'metrics' in result:
                    metrics = result['metrics']
                    f.write(f"| {model_name} | {result['num_predictions']} | "
                           f"{metrics.get('rmse', 0):.4f} | "
                           f"{metrics.get('r2', 0):.4f} | "
                           f"{metrics.get('pearson_r', 0):.4f} | "
                           f"{metrics.get('mae', 0):.4f} |\n")
            
            # Best performing model
            if results:
                best_model = min(results.items(), 
                               key=lambda x: x[1].get('metrics', {}).get('rmse', float('inf')) 
                               if x[1] else float('inf'))
                f.write(f"\n**Best Performing Model:** {best_model[0]} "
                       f"(RMSE: {best_model[1]['metrics'].get('rmse', 0):.4f})\n\n")
            
            # Error analysis
            if error_analysis:
                f.write("## Error Analysis\n\n")
                for model_name, analysis in error_analysis.items():
                    f.write(f"### {model_name}\n\n")
                    
                    error_stats = analysis.get('error_statistics', {})
                    f.write("**Error Statistics:**\n")
                    f.write(f"- Mean Error: {error_stats.get('mean_error', 0):.4f}\n")
                    f.write(f"- Mean Absolute Error: {error_stats.get('mean_absolute_error', 0):.4f}\n")
                    f.write(f"- Standard Deviation: {error_stats.get('std_error', 0):.4f}\n")
                    f.write(f"- Maximum Error: {error_stats.get('max_error', 0):.4f}\n\n")
                    
                    # Affinity range analysis
                    range_analysis = analysis.get('affinity_range_analysis', {})
                    if range_analysis:
                        f.write("**Performance by Affinity Range:**\n")
                        for range_name, range_stats in range_analysis.items():
                            f.write(f"- {range_name}: {range_stats['count']} samples, "
                                   f"MAE: {range_stats['mean_absolute_error']:.4f}\n")
                        f.write("\n")
            
            # Performance stats
            f.write("## Performance Statistics\n\n")
            for model_name, result in results.items():
                if result and 'performance_stats' in result:
                    perf = result['performance_stats']
                    f.write(f"### {model_name}\n")
                    f.write(f"- Total Predictions: {perf.get('total_predictions', 0)}\n")
                    f.write(f"- Average Prediction Time: {perf.get('avg_prediction_time', 0):.4f}s\n")
                    f.write(f"- Predictions per Second: {perf.get('predictions_per_second', 0):.2f}\n")
                    f.write(f"- Total Evaluation Time: {result.get('evaluation_time', 0):.2f}s\n\n")
            
            # Configuration
            f.write("## Evaluation Configuration\n\n")
            f.write(f"- Batch Size: {args.batch_size}\n")
            f.write(f"- Max Samples: {args.max_samples or 'All'}\n")
            f.write(f"- Device: {args.device}\n")
            f.write(f"- Random Seed: {args.seed}\n")
        
        logger.info(f"Evaluation report saved to {report_path}")
        
    except Exception as e:
        logger.warning(f"Failed to generate evaluation report: {e}")


def main():
    """Main evaluation function."""
    # Parse arguments
    args = parse_arguments()
    
    # Setup
    setup_directories(args.output_dir)
    device = setup_device(args.device)
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(
        name='ModelEvaluation',
        log_file=f'./logs/model_evaluation_{timestamp}.log',
        level=args.log_level
    )
    
    logger.info("="*80)
    logger.info("MODEL EVALUATION - ENHANCED DTA PROJECT")
    logger.info("="*80)
    logger.info(f"Arguments: {vars(args)}")
    logger.info(f"Device: {device}")
    
    try:
        # Load models
        models = load_models(args.model_paths, args.model_names, device, logger)
        
        if not models:
            logger.error("No models loaded successfully")
            return 1
        
        # Setup data
        data_loader, data_type = setup_data(args, logger)
        
        # Evaluate each model
        logger.info("Starting model evaluation...")
        evaluation_start = time.time()
        
        results = {}
        for model_name, model in models.items():
            result = evaluate_single_model(
                model, data_loader, args.max_samples, model_name, logger
            )
            results[model_name] = result
        
        total_evaluation_time = time.time() - evaluation_start
        logger.info(f"All models evaluated in {total_evaluation_time:.2f} seconds")
        
        # Perform detailed analysis
        error_analysis = {}
        if args.error_analysis:
            error_analysis = perform_error_analysis(results, logger)
        
        # Bootstrap confidence intervals
        if args.bootstrap_ci:
            logger.info("Calculating bootstrap confidence intervals...")
            for model_name, result in results.items():
                if result and 'predictions' in result:
                    ci = calculate_bootstrap_ci(
                        result['targets'], result['predictions'], args.n_bootstrap
                    )
                    result['confidence_intervals'] = ci
        
        # Save results
        save_evaluation_results(results, error_analysis, args, logger)
        
        # Create visualizations
        create_evaluation_plots(results, args, logger)
        create_evaluation_dashboard(results, args, logger)
        
        # Generate report
        generate_evaluation_report(results, error_analysis, args, logger)
        
        # Final summary
        logger.info("="*80)
        logger.info("EVALUATION COMPLETED SUCCESSFULLY")
        logger.info("="*80)
        
        logger.info("Model Performance Summary:")
        for model_name, result in results.items():
            if result and 'metrics' in result:
                metrics = result['metrics']
                logger.info(f"  {model_name}:")
                logger.info(f"    RMSE: {metrics.get('rmse', 0):.4f}")
                logger.info(f"    R²: {metrics.get('r2', 0):.4f}")
                logger.info(f"    Correlation: {metrics.get('pearson_r', 0):.4f}")
        
        logger.info(f"\nResults saved to: {args.output_dir}")
        logger.info(f"Total evaluation time: {total_evaluation_time:.2f} seconds")
        logger.info("="*80)
        
        return 0
        
    except Exception as e:
        logger.error(f"Model evaluation failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())
