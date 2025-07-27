"""
Visualization Utilities for Enhanced DTA Project
Comprehensive plotting and analysis visualization tools.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from pathlib import Path
import torch
from rdkit import Chem
from rdkit.Chem import Draw, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
import py3Dmol
import base64
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')


class DTAVisualizer:
    """Comprehensive visualization toolkit for DTA prediction."""
    
    def __init__(self, config: Dict = None):
        """Initialize visualizer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Setup matplotlib style
        self._setup_matplotlib_style()
        
        # Color palettes
        self.color_palette = self.config.get('color_palette', 'viridis')
        self.figure_size = self.config.get('figure_size', (10, 8))
        self.dpi = self.config.get('dpi', 300)
        _format = self.config.get('save_format', 'png')
        self.interactive = self.config.get('interactive', True)
    
    def _setup_matplotlib_style(self):
        """Setup matplotlib style settings."""
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette(self.color_palette)
        
        # Font settings
        plt.rcParams.update({
            'font.size': 12,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 11,
            'figure.titlesize': 16,
            'figure.dpi': self.dpi
        })
    
    def plot_training_curves(self, history: Dict[str, List[float]], 
                           save_path: Optional[str] = None) -> plt.Figure:
        """Plot training and validation curves.
        
        Args:
            history: Training history dictionary
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Training Progress', fontsize=16, fontweight='bold')
        
        epochs = range(1, len(history.get('train_loss', [])) + 1)
        
        # Loss curves
        if 'train_loss' in history:
            axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
        if 'val_loss' in history:
            axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Learning rate
        if 'learning_rate' in history:
            axes[0, 1].plot(epochs, history['learning_rate'], 'g-', linewidth=2)
            axes[0, 1].set_title('Learning Rate Schedule')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Learning Rate')
            axes[0, 1].set_yscale('log')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Memory usage
        if 'memory_usage' in history:
            axes[1, 0].plot(epochs, history['memory_usage'], 'm-', linewidth=2)
            axes[1, 0].set_title('GPU Memory Usage')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Memory (GB)')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Metrics comparison
        metric_keys = [k for k in history.keys() if k not in ['train_loss', 'val_loss', 'learning_rate', 'memory_usage']]
        if metric_keys:
            for i, key in enumerate(metric_keys[:3]):  # Show up to 3 metrics
                axes[1, 1].plot(epochs, history[key], label=key, linewidth=2)
            
            axes[1, 1].set_title('Additional Metrics')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Metric Value')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            self.logger.info(f"Training curves saved to {save_path}")
        
        return fig
    
    def plot_predictions_vs_actual(self, y_true: np.ndarray, y_pred: np.ndarray,
                                  model_name: str = "Model", 
                                  save_path: Optional[str] = None) -> plt.Figure:
        """Plot predictions vs actual values.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Model name for title
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{model_name} - Prediction Analysis', fontsize=16, fontweight='bold')
        
        # Scatter plot
        axes[0, 0].scatter(y_true, y_pred, alpha=0.6, s=20)
        
        # Perfect prediction line
        min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        # Linear regression line
        from scipy import stats
        slope, intercept, r_value, p_value, std_err = stats.linregress(y_true, y_pred)
        line = slope * np.array([min_val, max_val]) + intercept
        axes[0, 0].plot([min_val, max_val], line, 'b-', linewidth=2, label=f'Fit Line (R²={r_value**2:.3f})')
        
        axes[0, 0].set_xlabel('True Values')
        axes[0, 0].set_ylabel('Predicted Values')
        axes[0, 0].set_title('Predictions vs Actual')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residuals plot
        residuals = y_pred - y_true
        axes[0, 1].scatter(y_true, residuals, alpha=0.6, s=20)
        axes[0, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, 1].set_xlabel('True Values')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residuals Plot')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Histogram of residuals
        axes[1, 0].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
        axes[1, 0].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Residuals Distribution')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Q-Q plot for normality check
        from scipy.stats import probplot
        probplot(residuals, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q Plot (Normality Check)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            self.logger.info(f"Prediction analysis saved to {save_path}")
        
        return fig
    
    def plot_molecular_structure(self, smiles: str, title: str = "Molecule",
                               save_path: Optional[str] = None, 
                               size: Tuple[int, int] = (400, 400)) -> Optional[str]:
        """Plot molecular structure from SMILES.
        
        Args:
            smiles: SMILES string
            title: Title for the plot
            save_path: Optional path to save image
            size: Image size (width, height)
            
        Returns:
            Base64 encoded image string if successful
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                self.logger.warning(f"Invalid SMILES: {smiles}")
                return None
            
            # Generate 2D coordinates
            rdDepictor.Compute2DCoords(mol)
            
            # Create drawer
            drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
            drawer.SetFontSize(12)
            
            # Draw molecule
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            
            # Get image data
            img_data = drawer.GetDrawingText()
            
            if save_path:
                with open(save_path, 'wb') as f:
                    f.write(img_data)
                self.logger.info(f"Molecular structure saved to {save_path}")
            
            # Return base64 encoded image
            return base64.b64encode(img_data).decode()
            
        except Exception as e:
            self.logger.error(f"Failed to plot molecular structure: {e}")
            return None
    
    def plot_protein_features(self, sequence: str, properties: Dict[str, Any],
                            save_path: Optional[str] = None) -> plt.Figure:
        """Plot protein sequence features and properties.
        
        Args:
            sequence: Protein sequence
            properties: Protein properties dictionary
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Protein Sequence Analysis', fontsize=16, fontweight='bold')
        
        # Amino acid composition
        from collections import Counter
        aa_counts = Counter(sequence)
        aa_names = list(aa_counts.keys())
        aa_freqs = [aa_counts[aa] / len(sequence) for aa in aa_names]
        
        axes[0, 0].bar(aa_names, aa_freqs)
        axes[0, 0].set_title('Amino Acid Composition')
        axes[0, 0].set_xlabel('Amino Acid')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Hydrophobicity plot
        hydrophobicity_scale = {
            'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5,
            'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8,
            'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
        }
        
        hydrophobicity = [hydrophobicity_scale.get(aa, 0) for aa in sequence]
        window_size = min(21, len(sequence) // 10)
        if window_size > 0:
            smoothed = np.convolve(hydrophobicity, np.ones(window_size)/window_size, mode='valid')
            axes[0, 1].plot(range(len(smoothed)), smoothed, 'b-', linewidth=2)
            axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.7)
            axes[0, 1].set_title(f'Hydrophobicity Profile (Window: {window_size})')
            axes[0, 1].set_xlabel('Position')
            axes[0, 1].set_ylabel('Hydrophobicity')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Secondary structure content
        if 'secondary_structure_content' in properties:
            ss_content = properties['secondary_structure_content']
            ss_labels = list(ss_content.keys())
            ss_values = list(ss_content.values())
            
            axes[1, 0].pie(ss_values, labels=ss_labels, autopct='%1.1f%%', startangle=90)
            axes[1, 0].set_title('Secondary Structure Content')
        
        # Protein properties summary
        props_to_show = {
            'Length': properties.get('length', 0),
            'MW (kDa)': properties.get('molecular_weight', 0) / 1000,
            'pI': properties.get('isoelectric_point', 0),
            'Charge': properties.get('charge', 0),
            'Hydrophobicity': properties.get('hydrophobicity', 0)
        }
        
        prop_names = list(props_to_show.keys())
        prop_values = list(props_to_show.values())
        
        bars = axes[1, 1].bar(prop_names, prop_values)
        axes[1, 1].set_title('Protein Properties')
        axes[1, 1].set_ylabel('Value')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Color bars based on values
        colors = plt.cm.viridis(np.linspace(0, 1, len(bars)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            self.logger.info(f"Protein features plot saved to {save_path}")
        
        return fig
    
    def create_interactive_scatter(self, x: np.ndarray, y: np.ndarray, 
                                 labels: Optional[List[str]] = None,
                                 title: str = "Interactive Scatter Plot",
                                 x_label: str = "X", y_label: str = "Y") -> go.Figure:
        """Create interactive scatter plot with Plotly.
        
        Args:
            x: X coordinates
            y: Y coordinates
            labels: Optional labels for hover
            title: Plot title
            x_label: X-axis label
            y_label: Y-axis label
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=x,
            y=y,
            mode='markers',
            marker=dict(
                size=8,
                color=y,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title=y_label)
            ),
            text=labels,
            hovertemplate=f'<b>{x_label}</b>: %{{x}}<br>' +
                         f'<b>{y_label}</b>: %{{y}}<br>' +
                         '<b>Label</b>: %{text}<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title=x_label,
            yaxis_title=y_label,
            hovermode='closest',
            template='plotly_white'
        )
        
        return fig
    
    def create_results_dashboard(self, results: Dict[str, Any], 
                               save_path: Optional[str] = None) -> go.Figure:
        """Create comprehensive results dashboard.
        
        Args:
            results: Results dictionary containing metrics and data
            save_path: Optional path to save HTML file
            
        Returns:
            Plotly dashboard figure
        """
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Model Comparison', 'Prediction Accuracy', 
                           'Error Distribution', 'Learning Curves',
                           'Memory Usage', 'Training Time'),
            specs=[[{"type": "bar"}, {"type": "scatter"}],
                   [{"type": "histogram"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "bar"}]]
        )
        
        # Model comparison (if multiple models)
        if 'model_metrics' in results:
            models = list(results['model_metrics'].keys())
            r2_scores = [results['model_metrics'][m].get('r2', 0) for m in models]
            
            fig.add_trace(
                go.Bar(x=models, y=r2_scores, name='R² Score', marker_color='skyblue'),
                row=1, col=1
            )
        
        # Prediction accuracy
        if 'predictions' in results and 'actual' in results:
            fig.add_trace(
                go.Scatter(
                    x=results['actual'], 
                    y=results['predictions'],
                    mode='markers',
                    name='Predictions',
                    marker=dict(color='blue', opacity=0.6)
                ),
                row=1, col=2
            )
            
            # Perfect prediction line
            min_val = min(min(results['actual']), min(results['predictions']))
            max_val = max(max(results['actual']), max(results['predictions']))
            fig.add_trace(
                go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode='lines',
                    name='Perfect Prediction',
                    line=dict(color='red', dash='dash')
                ),
                row=1, col=2
            )
        
        # Error distribution
        if 'predictions' in results and 'actual' in results:
            errors = np.array(results['predictions']) - np.array(results['actual'])
            fig.add_trace(
                go.Histogram(x=errors, name='Residuals', marker_color='lightgreen'),
                row=2, col=1
            )
        
        # Learning curves
        if 'training_history' in results:
            history = results['training_history']
            epochs = list(range(1, len(history.get('train_loss', [])) + 1))
            
            if 'train_loss' in history:
                fig.add_trace(
                    go.Scatter(x=epochs, y=history['train_loss'], 
                             name='Train Loss', line=dict(color='blue')),
                    row=2, col=2
                )
            
            if 'val_loss' in history:
                fig.add_trace(
                    go.Scatter(x=epochs, y=history['val_loss'], 
                             name='Val Loss', line=dict(color='red')),
                    row=2, col=2
                )
        
        # Memory usage
        if 'memory_usage' in results:
            memory_data = results['memory_usage']
            fig.add_trace(
                go.Scatter(x=list(range(len(memory_data))), y=memory_data,
                         name='GPU Memory', line=dict(color='purple')),
                row=3, col=1
            )
        
        # Training time comparison
        if 'training_times' in results:
            models = list(results['training_times'].keys())
            times = list(results['training_times'].values())
            
            fig.add_trace(
                go.Bar(x=models, y=times, name='Training Time', 
                      marker_color='orange'),
                row=3, col=2
            )
        
        # Update layout
        fig.update_layout(
            height=1200,
            title_text="Enhanced DTA Prediction Results Dashboard",
            showlegend=True,
            template='plotly_white'
        )
        
        if save_path:
            fig.write_html(save_path)
            self.logger.info(f"Dashboard saved to {save_path}")
        
        return fig
    
    def plot_model_comparison(self, model_results: Dict[str, Dict[str, float]],
                            save_path: Optional[str] = None) -> plt.Figure:
        """Plot comparison between different models.
        
        Args:
            model_results: Dictionary with model names and their metrics
            save_path: Optional path to save figure
            
        Returns:
            Matplotlib figure
        """
        models = list(model_results.keys())
        metrics = list(next(iter(model_results.values())).keys())
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Comparison', fontsize=16, fontweight='bold')
        
        # Bar plots for different metrics
        x = np.arange(len(models))
        width = 0.8 / len(metrics)
        
        for i, ax in enumerate(axes.flat):
            if i < len(metrics):
                metric = metrics[i]
                values = [model_results[model][metric] for model in models]
                
                bars = ax.bar(x, values, width, label=metric)
                ax.set_title(f'{metric.replace("_", " ").title()}')
                ax.set_xlabel('Models')
                ax.set_ylabel(metric.replace("_", " ").title())
                ax.set_xticks(x)
                ax.set_xticklabels(models, rotation=45)
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{value:.3f}', ha='center', va='bottom')
                
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            self.logger.info(f"Model comparison saved to {save_path}")
        
        return fig
    
    def save_all_plots(self, output_dir: str, results: Dict[str, Any]):
        """Save all visualization plots to output directory.
        
        Args:
            output_dir: Output directory path
            results: Results dictionary
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Training curves
        if 'training_history' in results:
            self.plot_training_curves(
                results['training_history'],
                save_path=output_path / f'training_curves.{self.save_format}'
            )
        
        # Prediction analysis
        if 'predictions' in results and 'actual' in results:
            self.plot_predictions_vs_actual(
                np.array(results['actual']),
                np.array(results['predictions']),
                save_path=output_path / f'predictions_vs_actual.{self.save_format}'
            )
        
        # Model comparison
        if 'model_metrics' in results:
            self.plot_model_comparison(
                results['model_metrics'],
                save_path=output_path / f'model_comparison.{self.save_format}'
            )
        
        # Interactive dashboard
        if self.interactive:
            dashboard = self.create_results_dashboard(results)
            dashboard.write_html(output_path / 'dashboard.html')
        
        self.logger.info(f"All plots saved to {output_path}")


# Convenience functions
def plot_training_curves(history: Dict[str, List[float]], save_path: Optional[str] = None) -> plt.Figure:
    """Plot training curves."""
    visualizer = DTAVisualizer()
    return visualizer.plot_training_curves(history, save_path)


def plot_predictions_vs_actual(y_true: np.ndarray, y_pred: np.ndarray, 
                              model_name: str = "Model", 
                              save_path: Optional[str] = None) -> plt.Figure:
    """Plot predictions vs actual values."""
    visualizer = DTAVisualizer()
    return visualizer.plot_predictions_vs_actual(y_true, y_pred, model_name, save_path)


def plot_molecular_structure(smiles: str, title: str = "Molecule",
                           save_path: Optional[str] = None) -> Optional[str]:
    """Plot molecular structure."""
    visualizer = DTAVisualizer()
    return visualizer.plot_molecular_structure(smiles, title, save_path)


def plot_protein_features(sequence: str, properties: Dict[str, Any],
                        save_path: Optional[str] = None) -> plt.Figure:
    """Plot protein features."""
    visualizer = DTAVisualizer()
    return visualizer.plot_protein_features(sequence, properties, save_path)


def create_results_dashboard(results: Dict[str, Any], 
                           save_path: Optional[str] = None) -> go.Figure:
    """Create results dashboard."""
    visualizer = DTAVisualizer()
    return visualizer.create_results_dashboard(results, save_path)
