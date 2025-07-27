# Ensemble prediction
"""
Ensemble Inference Module for Enhanced DTA Project
Multi-model ensemble prediction with advanced aggregation strategies.
"""

import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Tuple, Any
import logging
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

from .predictor import DTAPredictor
from ..utils.logging_utils import setup_logger, log_memory_usage
from ..training.memory_efficient import clear_gpu_cache


class EnsembleDTAPredictor:
    """Ensemble predictor combining multiple DTA models."""
    
    def __init__(self, model_configs: List[Dict[str, str]], 
                 ensemble_method: str = 'weighted_average',
                 weights: Optional[List[float]] = None,
                 device: Optional[torch.device] = None):
        """Initialize ensemble predictor.
        
        Args:
            model_configs: List of model configuration dictionaries
                          Each dict should have 'model_path' and optionally 'config_path'
            ensemble_method: Method for combining predictions
            weights: Optional weights for weighted ensemble
            device: Computation device
        """
        self.model_configs = model_configs
        self.ensemble_method = ensemble_method
        self.weights = weights or [1.0 / len(model_configs)] * len(model_configs)
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Validate weights
        if len(self.weights) != len(model_configs):
            raise ValueError("Number of weights must match number of models")
        
        # Normalize weights
        weight_sum = sum(self.weights)
        self.weights = [w / weight_sum for w in self.weights]
        
        # Setup logging
        self.logger = setup_logger(
            name="EnsembleDTAPredictor",
            log_file="./logs/ensemble_inference.log"
        )
        
        # Initialize predictors
        self.predictors = []
        self.model_names = []
        self.is_loaded = False
        
        # Performance tracking
        self.ensemble_times = []
        self.individual_times = {i: [] for i in range(len(model_configs))}
        
        self.logger.info(f"EnsembleDTAPredictor initialized with {len(model_configs)} models")
        self.logger.info(f"Ensemble method: {ensemble_method}")
        self.logger.info(f"Model weights: {[f'{w:.3f}' for w in self.weights]}")
    
    def load_models(self, parallel: bool = False):
        """Load all models in the ensemble.
        
        Args:
            parallel: Whether to load models in parallel (may cause memory issues)
        """
        self.logger.info("Loading ensemble models...")
        
        if parallel and len(self.model_configs) > 1:
            self._load_models_parallel()
        else:
            self._load_models_sequential()
        
        self.is_loaded = True
        self.logger.info("All ensemble models loaded successfully")
    
    def _load_models_sequential(self):
        """Load models sequentially."""
        for i, config in enumerate(self.model_configs):
            self.logger.info(f"Loading model {i+1}/{len(self.model_configs)}: {config['model_path']}")
            
            predictor = DTAPredictor(
                model_path=config['model_path'],
                config_path=config.get('config_path'),
                device=self.device
            )
            predictor.load_model()
            
            self.predictors.append(predictor)
            self.model_names.append(Path(config['model_path']).stem)
            
            # Clear cache between model loads
            clear_gpu_cache()
    
    def _load_models_parallel(self):
        """Load models in parallel (use with caution - high memory usage)."""
        def load_single_model(config, index):
            predictor = DTAPredictor(
                model_path=config['model_path'],
                config_path=config.get('config_path'),
                device=torch.device('cpu')  # Load on CPU first
            )
            predictor.load_model()
            return index, predictor, Path(config['model_path']).stem
        
        with ThreadPoolExecutor(max_workers=min(4, len(self.model_configs))) as executor:
            futures = {
                executor.submit(load_single_model, config, i): i 
                for i, config in enumerate(self.model_configs)
            }
            
            results = [None] * len(self.model_configs)
            for future in as_completed(futures):
                index, predictor, name = future.result()
                # Move to target device
                predictor.model.to(self.device)
                results[index] = (predictor, name)
        
        # Sort by original order
        for predictor, name in results:
            self.predictors.append(predictor)
            self.model_names.append(name)
    
    def predict_single(self, smiles: str, protein_sequence: str, 
                      return_individual: bool = False) -> Dict[str, Any]:
        """Predict affinity for a single drug-protein pair using ensemble.
        
        Args:
            smiles: Drug SMILES string
            protein_sequence: Protein sequence
            return_individual: Whether to return individual model predictions
            
        Returns:
            Ensemble prediction result
        """
        if not self.is_loaded:
            self.load_models()
        
        start_time = time.time()
        
        # Get predictions from all models
        individual_predictions = []
        individual_results = {}
        
        for i, (predictor, model_name) in enumerate(zip(self.predictors, self.model_names)):
            model_start_time = time.time()
            
            try:
                result = predictor.predict_single(smiles, protein_sequence)
                individual_predictions.append(result['affinity'])
                
                if return_individual:
                    individual_results[model_name] = result
                
                model_time = time.time() - model_start_time
                self.individual_times[i].append(model_time)
                
            except Exception as e:
                self.logger.warning(f"Model {model_name} prediction failed: {e}")
                individual_predictions.append(None)
                
                if return_individual:
                    individual_results[model_name] = {
                        'affinity': None,
                        'error': str(e)
                    }
        
        # Combine predictions
        ensemble_affinity, confidence = self._combine_predictions(individual_predictions)
        
        ensemble_time = time.time() - start_time
        self.ensemble_times.append(ensemble_time)
        
        result = {
            'ensemble_affinity': ensemble_affinity,
            'ensemble_confidence': confidence,
            'ensemble_method': self.ensemble_method,
            'model_weights': self.weights,
            'prediction_time': ensemble_time,
            'smiles': smiles,
            'protein_sequence': protein_sequence[:50] + '...' if len(protein_sequence) > 50 else protein_sequence
        }
        
        if return_individual:
            result['individual_predictions'] = individual_results
            result['raw_predictions'] = individual_predictions
        
        return result
    
    def predict_batch(self, drug_protein_pairs: List[Tuple[str, str]], 
                     batch_size: int = 32, return_individual: bool = False,
                     use_memory_efficient: bool = True) -> List[Dict[str, Any]]:
        """Predict affinities for a batch using ensemble.
        
        Args:
            drug_protein_pairs: List of (SMILES, protein_sequence) tuples
            batch_size: Batch size for processing
            return_individual: Whether to return individual model predictions
            use_memory_efficient: Whether to use memory-efficient processing
            
        Returns:
            List of ensemble prediction results
        """
        if not self.is_loaded:
            self.load_models()
        
        total_pairs = len(drug_protein_pairs)
        self.logger.info(f"Ensemble prediction for {total_pairs} pairs")
        
        if use_memory_efficient:
            return self._predict_batch_memory_efficient(
                drug_protein_pairs, batch_size, return_individual
            )
        else:
            return self._predict_batch_standard(
                drug_protein_pairs, batch_size, return_individual
            )
    
    def _predict_batch_memory_efficient(self, drug_protein_pairs: List[Tuple[str, str]], 
                                      batch_size: int, return_individual: bool) -> List[Dict[str, Any]]:
        """Memory-efficient batch prediction by processing one model at a time.
        
        Args:
            drug_protein_pairs: List of (SMILES, protein_sequence) tuples
            batch_size: Batch size for processing
            return_individual: Whether to return individual predictions
            
        Returns:
            List of ensemble prediction results
        """
        total_pairs = len(drug_protein_pairs)
        all_predictions = {i: [] for i in range(len(self.predictors))}
        
        # Get predictions from each model sequentially
        for i, (predictor, model_name) in enumerate(zip(self.predictors, self.model_names)):
            self.logger.info(f"Processing model {i+1}/{len(self.predictors)}: {model_name}")
            
            # Move only current model to GPU
            if i > 0:
                # Move previous model to CPU
                self.predictors[i-1].model.cpu()
                clear_gpu_cache()
            
            predictor.model.to(self.device)
            
            # Get batch predictions
            model_results = predictor.predict_batch(drug_protein_pairs, batch_size)
            
            # Extract affinities
            model_affinities = [r['affinity'] for r in model_results]
            all_predictions[i] = model_affinities
        
        # Move last model to CPU
        if self.predictors:
            self.predictors[-1].model.cpu()
            clear_gpu_cache()
        
        # Combine predictions
        ensemble_results = []
        for pair_idx in range(total_pairs):
            individual_preds = [all_predictions[model_idx][pair_idx] 
                              for model_idx in range(len(self.predictors))]
            
            ensemble_affinity, confidence = self._combine_predictions(individual_preds)
            
            smiles, protein_seq = drug_protein_pairs[pair_idx]
            result = {
                'ensemble_affinity': ensemble_affinity,
                'ensemble_confidence': confidence,
                'ensemble_method': self.ensemble_method,
                'smiles': smiles,
                'protein_sequence': protein_seq[:50] + '...' if len(protein_seq) > 50 else protein_seq
            }
            
            if return_individual:
                result['individual_predictions'] = {
                    self.model_names[i]: {'affinity': pred} 
                    for i, pred in enumerate(individual_preds)
                }
                result['raw_predictions'] = individual_preds
            
            ensemble_results.append(result)
        
        return ensemble_results
    
    def _predict_batch_standard(self, drug_protein_pairs: List[Tuple[str, str]], 
                              batch_size: int, return_individual: bool) -> List[Dict[str, Any]]:
        """Standard batch prediction with all models in memory.
        
        Args:
            drug_protein_pairs: List of (SMILES, protein_sequence) tuples
            batch_size: Batch size for processing
            return_individual: Whether to return individual predictions
            
        Returns:
            List of ensemble prediction results
        """
        results = []
        total_pairs = len(drug_protein_pairs)
        
        for i in range(0, total_pairs, batch_size):
            batch_pairs = drug_protein_pairs[i:i + batch_size]
            batch_start_time = time.time()
            
            # Get predictions from all models for this batch
            batch_individual_predictions = {j: [] for j in range(len(self.predictors))}
            
            for j, (predictor, model_name) in enumerate(zip(self.predictors, self.model_names)):
                try:
                    batch_results = predictor.predict_batch(batch_pairs, len(batch_pairs))
                    batch_affinities = [r['affinity'] for r in batch_results]
                    batch_individual_predictions[j] = batch_affinities
                except Exception as e:
                    self.logger.warning(f"Model {model_name} batch prediction failed: {e}")
                    batch_individual_predictions[j] = [None] * len(batch_pairs)
            
            # Combine predictions for each pair in batch
            for pair_idx in range(len(batch_pairs)):
                individual_preds = [batch_individual_predictions[model_idx][pair_idx] 
                                  for model_idx in range(len(self.predictors))]
                
                ensemble_affinity, confidence = self._combine_predictions(individual_preds)
                
                smiles, protein_seq = batch_pairs[pair_idx]
                result = {
                    'ensemble_affinity': ensemble_affinity,
                    'ensemble_confidence': confidence,
                    'ensemble_method': self.ensemble_method,
                    'smiles': smiles,
                    'protein_sequence': protein_seq[:50] + '...' if len(protein_seq) > 50 else protein_seq
                }
                
                if return_individual:
                    result['individual_predictions'] = {
                        self.model_names[i]: {'affinity': pred} 
                        for i, pred in enumerate(individual_preds)
                    }
                    result['raw_predictions'] = individual_preds
                
                results.append(result)
            
            batch_time = time.time() - batch_start_time
            processed = min(i + batch_size, total_pairs)
            self.logger.info(
                f"Processed {processed}/{total_pairs} pairs "
                f"({processed/total_pairs*100:.1f}%) in {batch_time:.2f}s"
            )
        
        return results
    
    def _combine_predictions(self, predictions: List[Optional[float]]) -> Tuple[Optional[float], float]:
        """Combine individual model predictions into ensemble prediction.
        
        Args:
            predictions: List of individual model predictions
            
        Returns:
            Tuple of (ensemble_prediction, confidence)
        """
        # Filter out None predictions
        valid_predictions = [(pred, weight) for pred, weight in zip(predictions, self.weights) 
                           if pred is not None]
        
        if not valid_predictions:
            return None, 0.0
        
        valid_preds, valid_weights = zip(*valid_predictions)
        
        # Normalize weights for valid predictions
        weight_sum = sum(valid_weights)
        if weight_sum == 0:
            normalized_weights = [1.0 / len(valid_weights)] * len(valid_weights)
        else:
            normalized_weights = [w / weight_sum for w in valid_weights]
        
        # Apply ensemble method
        if self.ensemble_method == 'weighted_average':
            ensemble_pred = sum(pred * weight for pred, weight in zip(valid_preds, normalized_weights))
        
        elif self.ensemble_method == 'simple_average':
            ensemble_pred = sum(valid_preds) / len(valid_preds)
        
        elif self.ensemble_method == 'median':
            ensemble_pred = np.median(valid_preds)
        
        elif self.ensemble_method == 'max':
            ensemble_pred = max(valid_preds)
        
        elif self.ensemble_method == 'min':
            ensemble_pred = min(valid_preds)
        
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")
        
        # Calculate confidence based on prediction agreement
        if len(valid_preds) > 1:
            pred_std = np.std(valid_preds)
            pred_mean = np.mean(valid_preds)
            # Higher agreement (lower std) = higher confidence
            confidence = max(0.1, 1.0 - min(1.0, pred_std / max(0.1, abs(pred_mean))))
        else:
            confidence = 0.5  # Medium confidence for single prediction
        
        # Adjust confidence based on number of successful predictions
        success_rate = len(valid_predictions) / len(predictions)
        confidence *= success_rate
        
        return float(ensemble_pred), float(confidence)
    
    def get_model_analysis(self, test_pairs: List[Tuple[str, str]], 
                          ground_truth: List[float]) -> Dict[str, Any]:
        """Analyze individual model performance and ensemble effectiveness.
        
        Args:
            test_pairs: List of test drug-protein pairs
            ground_truth: List of ground truth affinities
            
        Returns:
            Analysis results dictionary
        """
        if not self.is_loaded:
            self.load_models()
        
        self.logger.info("Performing model analysis...")
        
        # Get predictions from all models
        all_predictions = {}
        individual_metrics = {}
        
        for i, (predictor, model_name) in enumerate(zip(self.predictors, self.model_names)):
            self.logger.info(f"Analyzing model: {model_name}")
            
            results = predictor.predict_batch(test_pairs)
            predictions = [r['affinity'] for r in results]
            
            # Calculate individual metrics
            valid_pairs = [(pred, true) for pred, true in zip(predictions, ground_truth) 
                          if pred is not None]
            
            if valid_pairs:
                pred_vals, true_vals = zip(*valid_pairs)
                from scipy.stats import pearsonr
                from sklearn.metrics import mean_squared_error, mean_absolute_error
                
                mse = mean_squared_error(true_vals, pred_vals)
                mae = mean_absolute_error(true_vals, pred_vals)
                correlation, p_value = pearsonr(true_vals, pred_vals)
                
                individual_metrics[model_name] = {
                    'mse': mse,
                    'rmse': np.sqrt(mse),
                    'mae': mae,
                    'correlation': correlation,
                    'p_value': p_value,
                    'valid_predictions': len(valid_pairs),
                    'total_predictions': len(predictions)
                }
            
            all_predictions[model_name] = predictions
        
        # Get ensemble predictions
        ensemble_results = self.predict_batch(test_pairs, return_individual=True)
        ensemble_predictions = [r['ensemble_affinity'] for r in ensemble_results]
        
        # Calculate ensemble metrics
        valid_ensemble_pairs = [(pred, true) for pred, true in zip(ensemble_predictions, ground_truth) 
                               if pred is not None]
        
        ensemble_metrics = {}
        if valid_ensemble_pairs:
            pred_vals, true_vals = zip(*valid_ensemble_pairs)
            
            mse = mean_squared_error(true_vals, pred_vals)
            mae = mean_absolute_error(true_vals, pred_vals)
            correlation, p_value = pearsonr(true_vals, pred_vals)
            
            ensemble_metrics = {
                'mse': mse,
                'rmse': np.sqrt(mse),
                'mae': mae,
                'correlation': correlation,
                'p_value': p_value,
                'valid_predictions': len(valid_ensemble_pairs),
                'total_predictions': len(ensemble_predictions)
            }
        
        # Analyze model agreement
        agreement_analysis = self._analyze_model_agreement(all_predictions)
        
        return {
            'individual_metrics': individual_metrics,
            'ensemble_metrics': ensemble_metrics,
            'agreement_analysis': agreement_analysis,
            'ensemble_method': self.ensemble_method,
            'model_weights': dict(zip(self.model_names, self.weights)),
            'test_size': len(test_pairs)
        }
    
    def _analyze_model_agreement(self, all_predictions: Dict[str, List]) -> Dict[str, Any]:
        """Analyze agreement between models.
        
        Args:
            all_predictions: Dictionary of model predictions
            
        Returns:
            Agreement analysis results
        """
        model_names = list(all_predictions.keys())
        num_samples = len(next(iter(all_predictions.values())))
        
        # Calculate pairwise correlations
        correlations = {}
        for i, model1 in enumerate(model_names):
            for j, model2 in enumerate(model_names[i+1:], i+1):
                pred1 = all_predictions[model1]
                pred2 = all_predictions[model2]
                
                # Filter valid predictions
                valid_pairs = [(p1, p2) for p1, p2 in zip(pred1, pred2) 
                              if p1 is not None and p2 is not None]
                
                if len(valid_pairs) > 1:
                    p1_vals, p2_vals = zip(*valid_pairs)
                    from scipy.stats import pearsonr
                    corr, p_val = pearsonr(p1_vals, p2_vals)
                    correlations[f"{model1}_vs_{model2}"] = {
                        'correlation': corr,
                        'p_value': p_val,
                        'valid_pairs': len(valid_pairs)
                    }
        
        # Calculate prediction variance for each sample
        prediction_variances = []
        for sample_idx in range(num_samples):
            sample_preds = [all_predictions[model][sample_idx] 
                           for model in model_names 
                           if all_predictions[model][sample_idx] is not None]
            
            if len(sample_preds) > 1:
                prediction_variances.append(np.var(sample_preds))
        
        avg_prediction_variance = np.mean(prediction_variances) if prediction_variances else 0
        
        return {
            'pairwise_correlations': correlations,
            'average_prediction_variance': avg_prediction_variance,
            'high_disagreement_samples': len([v for v in prediction_variances if v > avg_prediction_variance * 2]),
            'total_variance_samples': len(prediction_variances)
        }
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get ensemble performance statistics.
        
        Returns:
            Performance statistics dictionary
        """
        stats = {
            'ensemble_method': self.ensemble_method,
            'num_models': len(self.predictors),
            'model_names': self.model_names,
            'model_weights': self.weights
        }
        
        if self.ensemble_times:
            stats.update({
                'total_ensemble_predictions': len(self.ensemble_times),
                'avg_ensemble_time': np.mean(self.ensemble_times),
                'total_ensemble_time': np.sum(self.ensemble_times)
            })
        
        # Individual model stats
        individual_stats = {}
        for i, model_name in enumerate(self.model_names):
            if self.individual_times[i]:
                individual_stats[model_name] = {
                    'avg_time': np.mean(self.individual_times[i]),
                    'total_predictions': len(self.individual_times[i]),
                    'total_time': np.sum(self.individual_times[i])
                }
        
        if individual_stats:
            stats['individual_model_stats'] = individual_stats
        
        return stats
    
    def save_ensemble_config(self, output_path: str):
        """Save ensemble configuration.
        
        Args:
            output_path: Output file path
        """
        config = {
            'model_configs': self.model_configs,
            'ensemble_method': self.ensemble_method,
            'weights': self.weights,
            'model_names': self.model_names
        }
        
        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Ensemble configuration saved to {output_path}")
    
    @classmethod
    def load_from_config(cls, config_path: str, device: Optional[torch.device] = None):
        """Load ensemble from configuration file.
        
        Args:
            config_path: Path to configuration file
            device: Computation device
            
        Returns:
            EnsembleDTAPredictor instance
        """
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        return cls(
            model_configs=config['model_configs'],
            ensemble_method=config['ensemble_method'],
            weights=config['weights'],
            device=device
        )
