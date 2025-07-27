"""
Model Comparison Suite for Enhanced DTA Project
Comprehensive framework for comparing DTA prediction models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
from scipy import stats
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class ModelComparisonSuite:
    """Comprehensive model comparison and evaluation suite."""
    
    def __init__(self, output_dir: str = "./results/comparison"):
        """Initialize comparison suite.
        
        Args:
            output_dir: Directory for saving results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Storage for results
        self.model_results = {}
        self.comparison_results = {}
        
    def add_model_results(self, model_name: str, predictions: np.ndarray, 
                         true_values: np.ndarray, model_type: str = "unknown",
                         training_time: float = None, inference_time: float = None):
        """Add results for a model.
        
        Args:
            model_name: Name of the model
            predictions: Model predictions
            true_values: Ground truth values
            model_type: Type of model (e.g., "neural", "ml", "ensemble")
            training_time: Training time in seconds
            inference_time: Inference time in seconds
        """
        # Calculate basic metrics
        mse = mean_squared_error(true_values, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(true_values, predictions)
        r2 = r2_score(true_values, predictions)
        
        # Calculate correlation
        correlation, p_value = stats.pearsonr(true_values, predictions)
        
        # Calculate additional metrics
        residuals = predictions - true_values
        mean_residual = np.mean(residuals)
        std_residual = np.std(residuals)
        
        self.model_results[model_name] = {
            'predictions': predictions,
            'true_values': true_values,
            'model_type': model_type,
            'metrics': {
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'correlation': correlation,
                'correlation_p_value': p_value,
                'mean_residual': mean_residual,
                'std_residual': std_residual
            },
            'performance': {
                'training_time': training_time,
                'inference_time': inference_time
            }
        }
        
        self.logger.info(f"Added results for {model_name}: RMSE={rmse:.4f}, R²={r2:.4f}")
    
    def perform_statistical_tests(self, reference_model: str = None) -> Dict[str, Dict]:
        """Perform statistical significance tests between models.
        
        Args:
            reference_model: Reference model for comparison (best model if None)
            
        Returns:
            Dictionary of statistical test results
        """
        if len(self.model_results) < 2:
            self.logger.warning("Need at least 2 models for statistical comparison")
            return {}
        
        # Choose reference model
        if reference_model is None:
            reference_model = min(self.model_results.keys(), 
                                key=lambda x: self.model_results[x]['metrics']['rmse'])
        
        if reference_model not in self.model_results:
            self.logger.error(f"Reference model {reference_model} not found")
            return {}
        
        ref_predictions = self.model_results[reference_model]['predictions']
        ref_true = self.model_results[reference_model]['true_values']
        
        statistical_results = {}
        
        for model_name, results in self.model_results.items():
            if model_name == reference_model:
                continue
            
            predictions = results['predictions']
            true_values = results['true_values']
            
            # Ensure same samples
            if len(predictions) != len(ref_predictions):
                self.logger.warning(f"Sample size mismatch for {model_name}")
                continue
            
            # Paired t-test on absolute errors
            ref_errors = np.abs(ref_predictions - ref_true)
            model_errors = np.abs(predictions - true_values)
            
            t_stat, p_value = stats.ttest_rel(ref_errors, model_errors)
            
            # Effect size (Cohen's d)
            pooled_std = np.sqrt((np.var(ref_errors) + np.var(model_errors)) / 2)
            cohens_d = (np.mean(ref_errors) - np.mean(model_errors)) / pooled_std
            
            # Wilcoxon signed-rank test (non-parametric)
            wilcoxon_stat, wilcoxon_p = stats.wilcoxon(ref_errors, model_errors)
            
            statistical_results[f"{reference_model}_vs_{model_name}"] = {
                'reference_model': reference_model,
                'comparison_model': model_name,
                'paired_t_test': {
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'significant': p_value < 0.05,
                    'reference_better': t_stat < 0
                },
                'effect_size': {
                    'cohens_d': cohens_d,
                    'interpretation': self._interpret_cohens_d(cohens_d)
                },
                'wilcoxon_test': {
                    'statistic': wilcoxon_stat,
                    'p_value': wilcoxon_p,
                    'significant': wilcoxon_p < 0.05
                }
            }
        
        self.comparison_results['statistical_tests'] = statistical_results
        return statistical_results
    
    def _interpret_cohens_d(self, d: float) -> str:
        """Interpret Cohen's d effect size."""
        abs_d = abs(d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"
    
    def perform_cross_validation_comparison(self, X: np.ndarray, y: np.ndarray,
                                          models: Dict, cv_folds: int = 5) -> Dict:
        """Perform cross-validation comparison of models.
        
        Args:
            X: Feature matrix
            y: Target values
            models: Dictionary of sklearn-compatible models
            cv_folds: Number of CV folds
            
        Returns:
            Cross-validation results
        """
        cv_results = {}
        kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        for model_name, model in models.items():
            try:
                # Perform cross-validation
                cv_scores = cross_val_score(model, X, y, cv=kfold, 
                                          scoring='neg_mean_squared_error')
                cv_rmse = np.sqrt(-cv_scores)
                
                cv_results[model_name] = {
                    'cv_rmse_scores': cv_rmse.tolist(),
                    'mean_cv_rmse': np.mean(cv_rmse),
                    'std_cv_rmse': np.std(cv_rmse),
                    'cv_folds': cv_folds
                }
                
                self.logger.info(f"{model_name} CV RMSE: {np.mean(cv_rmse):.4f} ± {np.std(cv_rmse):.4f}")
                
            except Exception as e:
                self.logger.error(f"CV failed for {model_name}: {e}")
        
        self.comparison_results['cross_validation'] = cv_results
        return cv_results
    
    def analyze_error_patterns(self) -> Dict[str, Dict]:
        """Analyze error patterns across models.
        
        Returns:
            Error analysis results
        """
        error_analysis = {}
        
        for model_name, results in self.model_results.items():
            predictions = results['predictions']
            true_values = results['true_values']
            residuals = predictions - true_values
            
            # Error distribution analysis
            error_analysis[model_name] = {
                'residual_stats': {
                    'mean': np.mean(residuals),
                    'std': np.std(residuals),
                    'skewness': stats.skew(residuals),
                    'kurtosis': stats.kurtosis(residuals),
                    'min': np.min(residuals),
                    'max': np.max(residuals),
                    'percentiles': {
                        '5': np.percentile(residuals, 5),
                        '25': np.percentile(residuals, 25),
                        '75': np.percentile(residuals, 75),
                        '95': np.percentile(residuals, 95)
                    }
                },
                'error_by_magnitude': self._analyze_errors_by_magnitude(true_values, residuals),
                'outlier_analysis': self._identify_outliers(residuals)
            }
        
        self.comparison_results['error_analysis'] = error_analysis
        return error_analysis
    
    def _analyze_errors_by_magnitude(self, true_values: np.ndarray, 
                                   residuals: np.ndarray) -> Dict:
        """Analyze errors by prediction magnitude."""
        # Create bins based on true values
        n_bins = 5
        bins = np.linspace(np.min(true_values), np.max(true_values), n_bins + 1)
        bin_indices = np.digitize(true_values, bins) - 1
        
        bin_analysis = {}
        for i in range(n_bins):
            mask = bin_indices == i
            if np.sum(mask) > 10:  # Enough samples
                bin_residuals = residuals[mask]
                bin_analysis[f'bin_{i}'] = {
                    'range': f"{bins[i]:.2f}-{bins[i+1]:.2f}",
                    'count': np.sum(mask),
                    'mean_error': np.mean(bin_residuals),
                    'rmse': np.sqrt(np.mean(bin_residuals**2)),
                    'mae': np.mean(np.abs(bin_residuals))
                }
        
        return bin_analysis
    
    def _identify_outliers(self, residuals: np.ndarray, 
                          method: str = 'iqr') -> Dict:
        """Identify prediction outliers."""
        if method == 'iqr':
            q1, q3 = np.percentile(residuals, [25, 75])
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            outliers = (residuals < lower_bound) | (residuals > upper_bound)
            
        elif method == 'zscore':
            z_scores = np.abs(stats.zscore(residuals))
            outliers = z_scores > 3
        
        return {
            'method': method,
            'outlier_count': np.sum(outliers),
            'outlier_percentage': np.sum(outliers) / len(residuals) * 100,
            'outlier_indices': np.where(outliers)[0].tolist()
        }
    
    def create_comparison_plots(self, save_plots: bool = True) -> Dict[str, str]:
        """Create comprehensive comparison plots.
        
        Args:
            save_plots: Whether to save plots to disk
            
        Returns:
            Dictionary of plot file paths
        """
        plot_paths = {}
        
        if len(self.model_results) < 2:
            self.logger.warning("Need at least 2 models for comparison plots")
            return plot_paths
        
        # 1. Performance comparison bar plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        model_names = list(self.model_results.keys())
        metrics = ['rmse', 'mae', 'r2', 'correlation']
        
        for i, metric in enumerate(metrics):
            ax = axes[i // 2, i % 2]
            values = [self.model_results[name]['metrics'][metric] for name in model_names]
            
            bars = ax.bar(model_names, values)
            ax.set_title(f'{metric.upper()}')
            ax.set_ylabel(metric.upper())
            ax.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_plots:
            plot_path = self.output_dir / 'performance_comparison.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plot_paths['performance_comparison'] = str(plot_path)
        else:
            plt.show()
        plt.close()
        
        # 2. Prediction scatter plots
        n_models = len(self.model_results)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 5))
        if n_models == 1:
            axes = [axes]
        
        fig.suptitle('Predictions vs Actual Values', fontsize=16, fontweight='bold')
        
        for i, (model_name, results) in enumerate(self.model_results.items()):
            ax = axes[i]
            predictions = results['predictions']
            true_values = results['true_values']
            
            ax.scatter(true_values, predictions, alpha=0.6, s=20)
            
            # Perfect prediction line
            min_val = min(true_values.min(), predictions.min())
            max_val = max(true_values.max(), predictions.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
            
            ax.set_xlabel('Actual Values')
            ax.set_ylabel('Predicted Values')
            ax.set_title(f'{model_name}\n(R² = {results["metrics"]["r2"]:.3f})')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plots:
            plot_path = self.output_dir / 'predictions_scatter.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plot_paths['predictions_scatter'] = str(plot_path)
        else:
            plt.show()
        plt.close()
        
        # 3. Residual analysis
        fig, axes = plt.subplots(2, n_models, figsize=(5*n_models, 10))
        if n_models == 1:
            axes = axes.reshape(-1, 1)
        
        fig.suptitle('Residual Analysis', fontsize=16, fontweight='bold')
        
        for i, (model_name, results) in enumerate(self.model_results.items()):
            predictions = results['predictions']
            true_values = results['true_values']
            residuals = predictions - true_values
            
            # Residuals vs predicted
            axes[0, i].scatter(predictions, residuals, alpha=0.6, s=20)
            axes[0, i].axhline(y=0, color='r', linestyle='--')
            axes[0, i].set_xlabel('Predicted Values')
            axes[0, i].set_ylabel('Residuals')
            axes[0, i].set_title(f'{model_name} - Residuals vs Predicted')
            axes[0, i].grid(True, alpha=0.3)
            
            # Residual histogram
            axes[1, i].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
            axes[1, i].axvline(x=0, color='r', linestyle='--')
            axes[1, i].set_xlabel('Residuals')
            axes[1, i].set_ylabel('Frequency')
            axes[1, i].set_title(f'{model_name} - Residual Distribution')
            axes[1, i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plots:
            plot_path = self.output_dir / 'residual_analysis.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plot_paths['residual_analysis'] = str(plot_path)
        else:
            plt.show()
        plt.close()
        
        return plot_paths
    
    def generate_comparison_report(self) -> str:
        """Generate comprehensive comparison report.
        
        Returns:
            Path to generated report
        """
        report_path = self.output_dir / 'model_comparison_report.md'
        
        with open(report_path, 'w') as f:
            f.write("# Model Comparison Report\n\n")
            f.write(f"**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Summary table
            f.write("## Performance Summary\n\n")
            f.write("| Model | Type | RMSE | MAE | R² | Correlation |\n")
            f.write("|-------|------|------|-----|----|-----------|\n")
            
            for model_name, results in self.model_results.items():
                metrics = results['metrics']
                f.write(f"| {model_name} | {results['model_type']} | "
                       f"{metrics['rmse']:.4f} | {metrics['mae']:.4f} | "
                       f"{metrics['r2']:.4f} | {metrics['correlation']:.4f} |\n")
            
            # Statistical tests
            if 'statistical_tests' in self.comparison_results:
                f.write("\n## Statistical Significance Tests\n\n")
                for comparison, test_results in self.comparison_results['statistical_tests'].items():
                    f.write(f"### {comparison}\n\n")
                    
                    t_test = test_results['paired_t_test']
                    f.write(f"- **Paired t-test:** t = {t_test['t_statistic']:.4f}, "
                           f"p = {t_test['p_value']:.4f}\n")
                    f.write(f"- **Significant:** {'Yes' if t_test['significant'] else 'No'}\n")
                    f.write(f"- **Effect size (Cohen's d):** {test_results['effect_size']['cohens_d']:.4f} "
                           f"({test_results['effect_size']['interpretation']})\n\n")
            
            # Error analysis
            if 'error_analysis' in self.comparison_results:
                f.write("## Error Analysis\n\n")
                for model_name, analysis in self.comparison_results['error_analysis'].items():
                    f.write(f"### {model_name}\n\n")
                    
                    stats_data = analysis['residual_stats']
                    f.write(f"- **Mean residual:** {stats_data['mean']:.4f}\n")
                    f.write(f"- **Std residual:** {stats_data['std']:.4f}\n")
                    f.write(f"- **Skewness:** {stats_data['skewness']:.4f}\n")
                    f.write(f"- **Outliers:** {analysis['outlier_analysis']['outlier_count']} "
                           f"({analysis['outlier_analysis']['outlier_percentage']:.1f}%)\n\n")
        
        self.logger.info(f"Comparison report saved to {report_path}")
        return str(report_path)
    
    def export_results(self, format: str = 'json') -> str:
        """Export all comparison results.
        
        Args:
            format: Export format ('json', 'csv', 'excel')
            
        Returns:
            Path to exported file
        """
        if format == 'json':
            import json
            export_path = self.output_dir / 'comparison_results.json'
            
            # Prepare data for JSON serialization
            json_data = {}
            for model_name, results in self.model_results.items():
                json_data[model_name] = {
                    'metrics': results['metrics'],
                    'model_type': results['model_type'],
                    'performance': results['performance']
                }
            
            json_data['comparisons'] = self.comparison_results
            
            with open(export_path, 'w') as f:
                json.dump(json_data, f, indent=2, default=str)
        
        elif format == 'csv':
            export_path = self.output_dir / 'comparison_results.csv'
            
            # Create DataFrame from results
            rows = []
            for model_name, results in self.model_results.items():
                row = {
                    'model_name': model_name,
                    'model_type': results['model_type'],
                    **results['metrics'],
                    **results['performance']
                }
                rows.append(row)
            
            df = pd.DataFrame(rows)
            df.to_csv(export_path, index=False)
        
        self.logger.info(f"Results exported to {export_path}")
        return str(export_path)
