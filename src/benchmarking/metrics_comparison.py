"""
Metrics Comparison Module for Enhanced DTA Project
Advanced metrics and comparison utilities for DTA model evaluation.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging


class MetricsComparison:
    """Advanced metrics comparison and analysis."""
    
    def __init__(self):
        """Initialize metrics comparison."""
        self.logger = logging.getLogger(__name__)
    
    def compare_model_metrics(self, model_results: Dict[str, Dict]) -> Dict[str, Dict]:
        """Compare metrics across multiple models.
        
        Args:
            model_results: Dictionary with model results
            
        Returns:
            Comparison analysis
        """
        if len(model_results) < 2:
            return {}
        
        comparison = {
            'ranking': self._rank_models(model_results),
            'statistical_comparison': self._statistical_comparison(model_results),
            'metric_analysis': self._analyze_metrics(model_results),
            'performance_gaps': self._calculate_performance_gaps(model_results)
        }
        
        return comparison
    
    def _rank_models(self, model_results: Dict[str, Dict]) -> Dict[str, Dict]:
        """Rank models by different metrics."""
        rankings = {}
        
        metrics_to_rank = ['rmse', 'mae', 'r2', 'correlation']
        
        for metric in metrics_to_rank:
            # Extract metric values
            metric_values = []
            for model_name, results in model_results.items():
                if 'metrics' in results and metric in results['metrics']:
                    metric_values.append((model_name, results['metrics'][metric]))
            
            if not metric_values:
                continue
            
            # Sort based on metric (lower is better for error metrics)
            reverse_sort = metric in ['r2', 'correlation']
            sorted_models = sorted(metric_values, key=lambda x: x[1], reverse=reverse_sort)
            
            rankings[metric] = {
                'ranking': [(rank + 1, name, value) for rank, (name, value) in enumerate(sorted_models)],
                'best_model': sorted_models[0][0],
                'best_value': sorted_models[0][1]
            }
        
        return rankings
    
    def _statistical_comparison(self, model_results: Dict[str, Dict]) -> Dict:
        """Perform statistical comparisons between models."""
        model_names = list(model_results.keys())
        n_models = len(model_names)
        
        if n_models < 2:
            return {}
        
        # Pairwise comparisons
        pairwise_tests = {}
        
        for i in range(n_models):
            for j in range(i + 1, n_models):
                model1_name = model_names[i]
                model2_name = model_names[j]
                
                model1_results = model_results[model1_name]
                model2_results = model_results[model2_name]
                
                if 'predictions' not in model1_results or 'predictions' not in model2_results:
                    continue
                
                # Perform statistical tests
                test_result = self._perform_pairwise_test(
                    model1_results['predictions'],
                    model1_results['true_values'],
                    model2_results['predictions'],
                    model2_results['true_values']
                )
                
                pairwise_tests[f"{model1_name}_vs_{model2_name}"] = test_result
        
        return {
            'pairwise_tests': pairwise_tests,
            'summary': self._summarize_statistical_tests(pairwise_tests)
        }
    
    def _perform_pairwise_test(self, pred1: np.ndarray, true1: np.ndarray,
                              pred2: np.ndarray, true2: np.ndarray) -> Dict:
        """Perform statistical test between two models."""
        # Calculate errors
        errors1 = np.abs(pred1 - true1)
        errors2 = np.abs(pred2 - true2)
        
        # Paired t-test
        t_stat, t_p = stats.ttest_rel(errors1, errors2)
        
        # Wilcoxon signed-rank test
        wilcoxon_stat, wilcoxon_p = stats.wilcoxon(errors1, errors2)
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt((np.var(errors1) + np.var(errors2)) / 2)
        cohens_d = (np.mean(errors1) - np.mean(errors2)) / pooled_std
        
        # Bootstrap confidence interval for difference in means
        bootstrap_diff = self._bootstrap_mean_difference(errors1, errors2)
        
        return {
            'paired_t_test': {
                't_statistic': float(t_stat),
                'p_value': float(t_p),
                'significant': t_p < 0.05
            },
            'wilcoxon_test': {
                'statistic': float(wilcoxon_stat),
                'p_value': float(wilcoxon_p),
                'significant': wilcoxon_p < 0.05
            },
            'effect_size': {
                'cohens_d': float(cohens_d),
                'interpretation': self._interpret_effect_size(cohens_d)
            },
            'bootstrap_ci': bootstrap_diff,
            'mean_errors': {
                'model1': float(np.mean(errors1)),
                'model2': float(np.mean(errors2)),
                'difference': float(np.mean(errors1) - np.mean(errors2))
            }
        }
    
    def _bootstrap_mean_difference(self, errors1: np.ndarray, errors2: np.ndarray,
                                  n_bootstrap: int = 1000, alpha: float = 0.05) -> Dict:
        """Bootstrap confidence interval for difference in means."""
        n_samples = len(errors1)
        bootstrap_diffs = []
        
        for _ in range(n_bootstrap):
            # Bootstrap sample
            indices = np.random.choice(n_samples, n_samples, replace=True)
            boot_errors1 = errors1[indices]
            boot_errors2 = errors2[indices]
            
            # Calculate difference in means
            diff = np.mean(boot_errors1) - np.mean(boot_errors2)
            bootstrap_diffs.append(diff)
        
        bootstrap_diffs = np.array(bootstrap_diffs)
        
        # Calculate confidence interval
        lower = np.percentile(bootstrap_diffs, (alpha/2) * 100)
        upper = np.percentile(bootstrap_diffs, (1 - alpha/2) * 100)
        
        return {
            'mean_difference': float(np.mean(bootstrap_diffs)),
            'confidence_interval': [float(lower), float(upper)],
            'confidence_level': 1 - alpha,
            'significant': not (lower <= 0 <= upper)  # CI doesn't contain 0
        }
    
    def _interpret_effect_size(self, cohens_d: float) -> str:
        """Interpret Cohen's d effect size."""
        abs_d = abs(cohens_d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"
    
    def _summarize_statistical_tests(self, pairwise_tests: Dict) -> Dict:
        """Summarize statistical test results."""
        significant_tests = 0
        total_tests = len(pairwise_tests)
        
        effect_sizes = []
        
        for test_name, test_result in pairwise_tests.items():
            if test_result['paired_t_test']['significant']:
                significant_tests += 1
            
            effect_sizes.append(abs(test_result['effect_size']['cohens_d']))
        
        return {
            'total_comparisons': total_tests,
            'significant_comparisons': significant_tests,
            'significance_rate': significant_tests / total_tests if total_tests > 0 else 0,
            'average_effect_size': float(np.mean(effect_sizes)) if effect_sizes else 0,
            'large_effect_count': sum(1 for es in effect_sizes if es >= 0.8)
        }
    
    def _analyze_metrics(self, model_results: Dict[str, Dict]) -> Dict:
        """Analyze metric distributions and relationships."""
        metrics_analysis = {}
        
        # Extract all metrics
        all_metrics = {}
        for model_name, results in model_results.items():
            if 'metrics' in results:
                for metric_name, value in results['metrics'].items():
                    if metric_name not in all_metrics:
                        all_metrics[metric_name] = []
                    all_metrics[metric_name].append(value)
        
        # Analyze each metric
        for metric_name, values in all_metrics.items():
            if len(values) > 1:
                metrics_analysis[metric_name] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'range': float(np.max(values) - np.min(values)),
                    'coefficient_of_variation': float(np.std(values) / np.mean(values)) if np.mean(values) != 0 else 0
                }
        
        # Correlation between metrics
        metric_correlations = self._calculate_metric_correlations(all_metrics)
        
        return {
            'metric_statistics': metrics_analysis,
            'metric_correlations': metric_correlations
        }
    
    def _calculate_metric_correlations(self, all_metrics: Dict[str, List]) -> Dict:
        """Calculate correlations between different metrics."""
        correlations = {}
        metric_names = list(all_metrics.keys())
        
        for i, metric1 in enumerate(metric_names):
            for j, metric2 in enumerate(metric_names[i+1:], i+1):
                values1 = all_metrics[metric1]
                values2 = all_metrics[metric2]
                
                if len(values1) == len(values2) and len(values1) > 2:
                    corr, p_value = stats.pearsonr(values1, values2)
                    correlations[f"{metric1}_vs_{metric2}"] = {
                        'correlation': float(corr),
                        'p_value': float(p_value),
                        'significant': p_value < 0.05
                    }
        
        return correlations
    
    def _calculate_performance_gaps(self, model_results: Dict[str, Dict]) -> Dict:
        """Calculate performance gaps between models."""
        gaps = {}
        
        # Find best and worst performing models for each metric
        for metric_name in ['rmse', 'mae', 'r2', 'correlation']:
            metric_values = []
            for model_name, results in model_results.items():
                if 'metrics' in results and metric_name in results['metrics']:
                    metric_values.append((model_name, results['metrics'][metric_name]))
            
            if len(metric_values) < 2:
                continue
            
            # Sort based on metric type
            reverse_sort = metric_name in ['r2', 'correlation']
            sorted_values = sorted(metric_values, key=lambda x: x[1], reverse=reverse_sort)
            
            best_model, best_value = sorted_values[0]
            worst_model, worst_value = sorted_values[-1]
            
            # Calculate gap
            if metric_name in ['r2', 'correlation']:
                gap = best_value - worst_value  # Higher is better
                relative_gap = gap / abs(worst_value) if worst_value != 0 else float('inf')
            else:
                gap = worst_value - best_value  # Lower is better
                relative_gap = gap / best_value if best_value != 0 else float('inf')
            
            gaps[metric_name] = {
                'best_model': best_model,
                'best_value': float(best_value),
                'worst_model': worst_model,
                'worst_value': float(worst_value),
                'absolute_gap': float(gap),
                'relative_gap_percent': float(relative_gap * 100)
            }
        
        return gaps
    
    def calculate_ensemble_potential(self, model_results: Dict[str, Dict]) -> Dict:
        """Calculate potential for ensemble improvement."""
        if len(model_results) < 2:
            return {}
        
        # Extract predictions from all models
        all_predictions = []
        true_values = None
        model_names = []
        
        for model_name, results in model_results.items():
            if 'predictions' in results and 'true_values' in results:
                all_predictions.append(results['predictions'])
                if true_values is None:
                    true_values = results['true_values']
                model_names.append(model_name)
        
        if len(all_predictions) < 2:
            return {}
        
        all_predictions = np.array(all_predictions)
        
        # Calculate ensemble predictions using different methods
        ensemble_methods = {
            'simple_average': np.mean(all_predictions, axis=0),
            'median': np.median(all_predictions, axis=0),
            'best_model_only': all_predictions[0]  # Assume first is best
        }
        
        ensemble_analysis = {}
        
        for method_name, ensemble_pred in ensemble_methods.items():
            # Calculate metrics for ensemble
            mse = mean_squared_error(true_values, ensemble_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(true_values, ensemble_pred)
            r2 = r2_score(true_values, ensemble_pred)
            
            correlation, _ = stats.pearsonr(true_values, ensemble_pred)
            
            ensemble_analysis[method_name] = {
                'rmse': float(rmse),
                'mae': float(mae),
                'r2': float(r2),
                'correlation': float(correlation)
            }
        
        # Calculate improvement potential
        best_individual_rmse = min(
            results['metrics']['rmse'] 
            for results in model_results.values() 
            if 'metrics' in results and 'rmse' in results['metrics']
        )
        
        ensemble_rmse = ensemble_analysis['simple_average']['rmse']
        improvement = (best_individual_rmse - ensemble_rmse) / best_individual_rmse * 100
        
        return {
            'ensemble_predictions': ensemble_analysis,
            'improvement_potential': {
                'best_individual_rmse': float(best_individual_rmse),
                'ensemble_rmse': float(ensemble_rmse),
                'improvement_percent': float(improvement)
            },
            'diversity_analysis': self._calculate_prediction_diversity(all_predictions)
        }
    
    def _calculate_prediction_diversity(self, all_predictions: np.ndarray) -> Dict:
        """Calculate diversity between model predictions."""
        n_models, n_samples = all_predictions.shape
        
        # Pairwise correlations between models
        correlations = []
        for i in range(n_models):
            for j in range(i+1, n_models):
                corr, _ = stats.pearsonr(all_predictions[i], all_predictions[j])
                correlations.append(corr)
        
        # Prediction variance for each sample
        sample_variances = np.var(all_predictions, axis=0)
        
        return {
            'average_pairwise_correlation': float(np.mean(correlations)),
            'min_pairwise_correlation': float(np.min(correlations)),
            'max_pairwise_correlation': float(np.max(correlations)),
            'average_prediction_variance': float(np.mean(sample_variances)),
            'high_disagreement_samples': int(np.sum(sample_variances > np.percentile(sample_variances, 90)))
        }


def calculate_advanced_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate advanced regression metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Dictionary of advanced metrics
    """
    # Basic metrics
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # Advanced metrics
    
    # Mean Absolute Percentage Error (MAPE)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
    
    # Symmetric Mean Absolute Percentage Error (SMAPE)
    smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_pred) + np.abs(y_true) + 1e-8)) * 100
    
    # Mean Absolute Scaled Error (MASE) - using naive forecast as baseline
    naive_mae = np.mean(np.abs(y_true[1:] - y_true[:-1])) if len(y_true) > 1 else mae
    mase = mae / max(naive_mae, 1e-8)
    
    # Explained Variance Score
    explained_var = 1 - np.var(y_true - y_pred) / np.var(y_true)
    
    # Concordance Correlation Coefficient
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    
    ccc = (2 * covariance) / (var_true + var_pred + (mean_true - mean_pred)**2)
    
    # Index of Agreement (Willmott's d)
    numerator = np.sum((y_pred - y_true)**2)
    denominator = np.sum((np.abs(y_pred - mean_true) + np.abs(y_true - mean_true))**2)
    willmotts_d = 1 - (numerator / max(denominator, 1e-8))
    
    return {
        'mse': float(mse),
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2),
        'mape': float(mape),
        'smape': float(smape),
        'mase': float(mase),
        'explained_variance': float(explained_var),
        'concordance_correlation': float(ccc),
        'willmotts_d': float(willmotts_d)
    }
