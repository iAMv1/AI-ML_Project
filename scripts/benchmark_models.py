#!/usr/bin/env python3
"""
Model Benchmarking Script for Enhanced DTA Project
Compare our models against established baselines.
"""

import os
import sys
import argparse
import logging
import time
import json
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from benchmarking.baseline_models import BaselineModels
from benchmarking.comparison_suite import ModelComparisonSuite
from inference.predictor import DTAPredictor
from training.metrics import DTAMetrics
from utils.logging_utils import setup_logger
from utils.visualization import create_results_dashboard


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark DTA models against baselines",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model paths
    parser.add_argument('--our-models', nargs='+', required=True,
                       help='Paths to our trained models')
    parser.add_argument('--model-names', nargs='+',
                       help='Names for our models')
    
    # Data
    parser.add_argument('--test-data', type=str, required=True,
                       help='Path to test dataset')
    parser.add_argument('--max-samples', type=int, default=5000,
                       help='Maximum test samples')
    
    # Benchmarking options
    parser.add_argument('--include-baselines', nargs='+',
                       default=['random_forest', 'svm', 'simple_neural'],
                       help='Baseline models to include')
    parser.add_argument('--cross-validation', action='store_true',
                       help='Perform cross-validation')
    parser.add_argument('--statistical-tests', action='store_true',
                       help='Perform statistical significance tests')
    
    # Output
    parser.add_argument('--output-dir', type=str, default='./results/benchmarking',
                       help='Output directory')
    parser.add_argument('--create-dashboard', action='store_true', default=True,
                       help='Create interactive comparison dashboard')
    
    # System
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--log-level', type=str, default='INFO',
                       help='Logging level')
    
    return parser.parse_args()


def load_test_data(data_path: str, max_samples: int) -> pd.DataFrame:
    """Load test dataset."""
    df = pd.read_csv(data_path)
    
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)
    
    return df


def train_baselines(baseline_models: Dict, train_df: pd.DataFrame, logger):
    """Train baseline models."""
    logger.info("Training baseline models...")
    
    smiles_list = train_df['SMILES'].tolist()
    protein_sequences = train_df['Target_Sequence'].tolist()
    affinities = train_df['Affinity'].tolist()
    
    trained_baselines = {}
    
    for name, model in baseline_models.items():
        try:
            logger.info(f"Training {name}...")
            start_time = time.time()
            
            if hasattr(model, 'fit'):
                # ML models
                model.fit(smiles_list, protein_sequences, affinities)
            else:
                # Neural models - would need proper training loop
                # For now, skip neural baselines in this simplified version
                logger.warning(f"Skipping neural baseline {name} - requires full training")
                continue
            
            training_time = time.time() - start_time
            logger.info(f"{name} trained in {training_time:.2f} seconds")
            
            trained_baselines[name] = model
            
        except Exception as e:
            logger.error(f"Failed to train {name}: {e}")
    
    return trained_baselines


def evaluate_models(our_models: Dict, baseline_models: Dict, 
                   test_df: pd.DataFrame, logger) -> Dict:
    """Evaluate all models on test data."""
    logger.info("Evaluating models...")
    
    results = {}
    metrics_calculator = DTAMetrics()
    
    smiles_list = test_df['SMILES'].tolist()
    protein_sequences = test_df['Target_Sequence'].tolist()
    true_affinities = test_df['Affinity'].values
    
    # Evaluate our models
    for name, model in our_models.items():
        logger.info(f"Evaluating our model: {name}")
        start_time = time.time()
        
        try:
            # Get predictions
            predictions = []
            for smiles, protein_seq in zip(smiles_list, protein_sequences):
                result = model.predict_single(smiles, protein_seq)
                predictions.append(result.get('affinity', 0.0))
            
            predictions = np.array(predictions)
            
            # Calculate metrics
            metrics = metrics_calculator.calculate_all_metrics(true_affinities, predictions)
            
            eval_time = time.time() - start_time
            
            results[name] = {
                'type': 'our_model',
                'predictions': predictions.tolist(),
                'metrics': metrics,
                'evaluation_time': eval_time
            }
            
            logger.info(f"{name} - RMSE: {metrics.get('rmse', 0):.4f}, "
                       f"R²: {metrics.get('r2', 0):.4f}")
            
        except Exception as e:
            logger.error(f"Failed to evaluate {name}: {e}")
    
    # Evaluate baseline models
    for name, model in baseline_models.items():
        logger.info(f"Evaluating baseline: {name}")
        start_time = time.time()
        
        try:
            predictions = model.predict(smiles_list, protein_sequences)
            predictions = np.array(predictions)
            
            metrics = metrics_calculator.calculate_all_metrics(true_affinities, predictions)
            
            eval_time = time.time() - start_time
            
            results[name] = {
                'type': 'baseline',
                'predictions': predictions.tolist(),
                'metrics': metrics,
                'evaluation_time': eval_time
            }
            
            logger.info(f"{name} - RMSE: {metrics.get('rmse', 0):.4f}, "
                       f"R²: {metrics.get('r2', 0):.4f}")
            
        except Exception as e:
            logger.error(f"Failed to evaluate baseline {name}: {e}")
    
    return results


def perform_statistical_tests(results: Dict, logger) -> Dict:
    """Perform statistical significance tests."""
    logger.info("Performing statistical significance tests...")
    
    from scipy import stats
    
    statistical_results = {}
    
    # Get our best model
    our_models = {name: res for name, res in results.items() if res['type'] == 'our_model'}
    if not our_models:
        return {}
    
    best_our_model = min(our_models.items(), key=lambda x: x[1]['metrics'].get('rmse', float('inf')))
    best_name, best_results = best_our_model
    
    best_predictions = np.array(best_results['predictions'])
    
    # Compare against each baseline
    baselines = {name: res for name, res in results.items() if res['type'] == 'baseline'}
    
    for baseline_name, baseline_results in baselines.items():
        baseline_predictions = np.array(baseline_results['predictions'])
        
        # Paired t-test on squared errors
        our_errors = (best_predictions - np.array([res['predictions'] for res in results.values() if res['type'] == 'our_model'][0]))**2
        baseline_errors = (baseline_predictions - np.array([res['predictions'] for res in results.values() if res['type'] == 'our_model'][0]))**2
        
        t_stat, p_value = stats.ttest_rel(our_errors, baseline_errors)
        
        statistical_results[f"{best_name}_vs_{baseline_name}"] = {
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'significant': p_value < 0.05,
            'our_model_better': t_stat < 0  # Lower error is better
        }
    
    return statistical_results


def create_comparison_report(results: Dict, statistical_tests: Dict, 
                           args, logger) -> str:
    """Create comprehensive comparison report."""
    logger.info("Creating comparison report...")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(args.output_dir) / f'benchmarking_report_{timestamp}.md'
    
    with open(report_path, 'w') as f:
        f.write("# Enhanced DTA Models - Benchmarking Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Model Performance Summary
        f.write("## Model Performance Summary\n\n")
        f.write("| Model | Type | RMSE | R² | Correlation | MAE | Eval Time (s) |\n")
        f.write("|-------|------|------|----|-----------|----|---------------|\n")
        
        # Sort by RMSE
        sorted_results = sorted(results.items(), key=lambda x: x[1]['metrics'].get('rmse', float('inf')))
        
        for name, result in sorted_results:
            metrics = result['metrics']
            model_type = "**Our Model**" if result['type'] == 'our_model' else "Baseline"
            
            f.write(f"| {name} | {model_type} | "
                   f"{metrics.get('rmse', 0):.4f} | "
                   f"{metrics.get('r2', 0):.4f} | "
                   f"{metrics.get('pearson_r', 0):.4f} | "
                   f"{metrics.get('mae', 0):.4f} | "
                   f"{result.get('evaluation_time', 0):.2f} |\n")
        
        # Best performing model
        best_model = sorted_results[0]
        f.write(f"\n**Best Performing Model:** {best_model[0]} ")
        f.write(f"(RMSE: {best_model[1]['metrics'].get('rmse', 0):.4f})\n\n")
        
        # Our models vs baselines
        our_models = [(name, res) for name, res in results.items() if res['type'] == 'our_model']
        baselines = [(name, res) for name, res in results.items() if res['type'] == 'baseline']
        
        if our_models and baselines:
            f.write("## Performance Comparison\n\n")
            
            best_our_rmse = min(res['metrics'].get('rmse', float('inf')) for _, res in our_models)
            best_baseline_rmse = min(res['metrics'].get('rmse', float('inf')) for _, res in baselines)
            
            improvement = ((best_baseline_rmse - best_our_rmse) / best_baseline_rmse) * 100
            
            f.write(f"- **Best Our Model RMSE:** {best_our_rmse:.4f}\n")
            f.write(f"- **Best Baseline RMSE:** {best_baseline_rmse:.4f}\n")
            f.write(f"- **Improvement:** {improvement:.1f}%\n\n")
        
        # Statistical significance
        if statistical_tests:
            f.write("## Statistical Significance Tests\n\n")
            f.write("| Comparison | t-statistic | p-value | Significant | Our Model Better |\n")
            f.write("|------------|-------------|---------|-------------|------------------|\n")
            
            for comparison, stats in statistical_tests.items():
                significant = "✓" if stats['significant'] else "✗"
                better = "✓" if stats['our_model_better'] else "✗"
                
                f.write(f"| {comparison} | {stats['t_statistic']:.4f} | "
                       f"{stats['p_value']:.4f} | {significant} | {better} |\n")
        
        # Configuration
        f.write("\n## Configuration\n\n")
        f.write(f"- Test samples: {len(results[list(results.keys())[0]]['predictions'])}\n")
        f.write(f"- Baselines included: {args.include_baselines}\n")
        f.write(f"- Random seed: {args.seed}\n")
    
    logger.info(f"Comparison report saved to {report_path}")
    return str(report_path)


def main():
    """Main benchmarking function."""
    args = parse_arguments()
    
    # Setup
    np.random.seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(
        name='ModelBenchmarking',
        log_file=f'./logs/benchmarking_{timestamp}.log',
        level=args.log_level
    )
    
    logger.info("="*80)
    logger.info("MODEL BENCHMARKING - ENHANCED DTA PROJECT")
    logger.info("="*80)
    
    try:
        # Load test data
        test_df = load_test_data(args.test_data, args.max_samples)
        logger.info(f"Loaded {len(test_df)} test samples")
        
        # Load our models
        our_models = {}
        model_names = args.model_names or [f"Model_{i+1}" for i in range(len(args.our_models))]
        
        for path, name in zip(args.our_models, model_names):
            logger.info(f"Loading our model: {name} from {path}")
            predictor = DTAPredictor(path)
            predictor.load_model()
            our_models[name] = predictor
        
        # Create and train baseline models
        baseline_creator = BaselineModels()
        baseline_config = {
            'simple_neural': {
                'mol_feature_dim': 1024,
                'prot_feature_dim': 100,
                'hidden_dim': 256
            }
        }
        
        all_baselines = baseline_creator.create_all_baselines(baseline_config)
        selected_baselines = {name: model for name, model in all_baselines.items() 
                            if name in args.include_baselines}
        
        # Train baselines (using training portion of data)
        train_size = int(0.8 * len(test_df))
        train_df = test_df.iloc[:train_size]
        test_df_final = test_df.iloc[train_size:]
        
        trained_baselines = train_baselines(selected_baselines, train_df, logger)
        
        # Evaluate all models
        results = evaluate_models(our_models, trained_baselines, test_df_final, logger)
        
        # Statistical tests
        statistical_tests = {}
        if args.statistical_tests:
            statistical_tests = perform_statistical_tests(results, logger)
        
        # Save results
        results_path = Path(args.output_dir) / f'benchmarking_results_{timestamp}.json'
        with open(results_path, 'w') as f:
            json.dump({
                'results': results,
                'statistical_tests': statistical_tests,
                'configuration': vars(args)
            }, f, indent=2)
        
        # Create report
        report_path = create_comparison_report(results, statistical_tests, args, logger)
        
        # Create dashboard
        if args.create_dashboard:
            dashboard_data = {
                'model_metrics': {name: res['metrics'] for name, res in results.items()},
                'predictions': results[list(results.keys())[0]]['predictions'],
                'actual': test_df_final['Affinity'].tolist()
            }
            
            dashboard_path = Path(args.output_dir) / f'benchmarking_dashboard_{timestamp}.html'
            create_results_dashboard(dashboard_data, str(dashboard_path))
            logger.info(f"Dashboard created: {dashboard_path}")
        
        # Final summary
        logger.info("="*80)
        logger.info("BENCHMARKING COMPLETED")
        logger.info("="*80)
        
        # Print top performers
        sorted_results = sorted(results.items(), key=lambda x: x[1]['metrics'].get('rmse', float('inf')))
        logger.info("Top 3 Performers (by RMSE):")
        for i, (name, result) in enumerate(sorted_results[:3]):
            model_type = "Our Model" if result['type'] == 'our_model' else "Baseline"
            rmse = result['metrics'].get('rmse', 0)
            r2 = result['metrics'].get('r2', 0)
            logger.info(f"  {i+1}. {name} ({model_type}): RMSE={rmse:.4f}, R²={r2:.4f}")
        
        logger.info(f"\nDetailed results: {results_path}")
        logger.info(f"Report: {report_path}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Benchmarking failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())
