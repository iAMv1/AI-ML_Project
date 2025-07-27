# Prediction interface
"""
Inference Module for Enhanced DTA Project
Single model prediction interface with comprehensive preprocessing.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Tuple, Any
import logging
from pathlib import Path
import pickle
import time
from contextlib import contextmanager

from ..models.base_model import BaseModel
from ..models import create_model
from ..data.utils import smiles_to_mol, mol_to_graph, validate_smiles, validate_protein_sequence
from ..utils.molecular import MolecularProcessor
from ..utils.protein import ProteinProcessor
from ..utils.logging_utils import setup_logger, log_memory_usage
from ..training.memory_efficient import clear_gpu_cache


class DTAPredictor:
    """Single model predictor for drug-target affinity prediction."""
    
    def __init__(self, model_path: str, config_path: Optional[str] = None, 
                 device: Optional[torch.device] = None):
        """Initialize DTA predictor.
        
        Args:
            model_path: Path to trained model
            config_path: Optional path to model configuration
            device: Computation device
        """
        self.model_path = Path(model_path)
        self.config_path = Path(config_path) if config_path else None
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Setup logging
        self.logger = setup_logger(
            name=f"DTAPredictor_{self.model_path.stem}",
            log_file="./logs/inference.log"
        )
        
        # Initialize processors
        self.molecular_processor = MolecularProcessor()
        self.protein_processor = ProteinProcessor()
        
        # Model and preprocessing state
        self.model = None
        self.model_config = None
        self.preprocessing_stats = None
        self.is_loaded = False
        
        # Performance tracking
        self.prediction_times = []
        self.batch_sizes = []
        
        self.logger.info(f"DTAPredictor initialized for model: {self.model_path}")
    
    def load_model(self):
        """Load the trained model and preprocessing statistics."""
        try:
            # Load model checkpoint
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Extract model configuration
            if 'config' in checkpoint:
                self.model_config = checkpoint['config']
            elif self.config_path and self.config_path.exists():
                import json
                with open(self.config_path, 'r') as f:
                    self.model_config = json.load(f)
            else:
                raise ValueError("Model configuration not found")
            
            # Determine model type from config or path
            model_type = self._determine_model_type()
            
            # Create and load model
            self.model = create_model(model_type, self.model_config)
            
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            # Move to device and set to eval mode
            self.model.to(self.device)
            self.model.eval()
            
            # Load preprocessing statistics if available
            preprocessing_path = self.model_path.parent / 'preprocessing_stats.pkl'
            if preprocessing_path.exists():
                with open(preprocessing_path, 'rb') as f:
                    self.preprocessing_stats = pickle.load(f)
            
            self.is_loaded = True
            self.logger.info(f"Model loaded successfully on {self.device}")
            
            # Log model information
            if hasattr(self.model, 'print_model_info'):
                self.model.print_model_info()
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
    
    def _determine_model_type(self) -> str:
        """Determine model type from configuration or path.
        
        Returns:
            Model type string
        """
        # Check config for model type
        if self.model_config and 'model_type' in self.model_config:
            return self.model_config['model_type']
        
        # Infer from model path
        path_str = str(self.model_path).lower()
        if 'esm2_qlora' in path_str or 'qlora' in path_str:
            return 'esm2_qlora'
        elif 'esm2_lora' in path_str or 'lora' in path_str:
            return 'esm2_lora'
        elif 'doublesg' in path_str:
            return 'doublesg_enhanced'
        elif 'ensemble' in path_str:
            return 'ensemble'
        else:
            # Default fallback
            return 'esm2_qlora'
    
    def preprocess_drug(self, smiles: Union[str, List[str]]) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Preprocess drug SMILES string(s).
        
        Args:
            smiles: SMILES string or list of SMILES strings
            
        Returns:
            Preprocessed drug data
        """
        if isinstance(smiles, str):
            return self._preprocess_single_drug(smiles)
        else:
            return [self._preprocess_single_drug(s) for s in smiles]
    
    def _preprocess_single_drug(self, smiles: str) -> Optional[torch.Tensor]:
        """Preprocess single drug SMILES.
        
        Args:
            smiles: SMILES string
            
        Returns:
            Preprocessed drug graph or None if invalid
        """
        # Validate SMILES
        if not validate_smiles(smiles):
            self.logger.warning(f"Invalid SMILES: {smiles}")
            return None
        
        # Convert to molecular graph
        mol = smiles_to_mol(smiles)
        if mol is None:
            return None
        
        graph = mol_to_graph(mol)
        if graph is None:
            return None
        
        # Move to device
        return graph.to(self.device)
    
    def preprocess_protein(self, sequence: Union[str, List[str]]) -> Union[torch.Tensor, List[str]]:
        """Preprocess protein sequence(s).
        
        Args:
            sequence: Protein sequence or list of sequences
            
        Returns:
            Preprocessed protein data
        """
        if isinstance(sequence, str):
            return self._preprocess_single_protein(sequence)
        else:
            return [self._preprocess_single_protein(s) for s in sequence]
    
    def _preprocess_single_protein(self, sequence: str) -> Union[torch.Tensor, str]:
        """Preprocess single protein sequence.
        
        Args:
            sequence: Protein sequence
            
        Returns:
            Preprocessed protein data
        """
        # Validate sequence
        if not validate_protein_sequence(sequence):
            self.logger.warning(f"Invalid protein sequence: {sequence[:50]}...")
            return None
        
        # Clean sequence
        cleaned_sequence = self.protein_processor.clean_sequence(sequence)
        
        # Return format depends on model type
        model_type = self._determine_model_type()
        if 'esm2' in model_type:
            # ESM2 models expect raw sequences
            return cleaned_sequence
        else:
            # DoubleSG models expect encoded sequences
            encoded = self.protein_processor.encode_sequence(cleaned_sequence, method='onehot')
            return encoded.to(self.device)
    
    def predict_single(self, smiles: str, protein_sequence: str) -> Dict[str, Any]:
        """Predict affinity for a single drug-protein pair.
        
        Args:
            smiles: Drug SMILES string
            protein_sequence: Protein sequence
            
        Returns:
            Prediction result dictionary
        """
        if not self.is_loaded:
            self.load_model()
        
        start_time = time.time()
        
        try:
            # Preprocess inputs
            drug_data = self.preprocess_drug(smiles)
            protein_data = self.preprocess_protein(protein_sequence)
            
            if drug_data is None or protein_data is None:
                return {
                    'affinity': None,
                    'confidence': 0.0,
                    'error': 'Preprocessing failed',
                    'prediction_time': time.time() - start_time
                }
            
            # Make prediction
            with torch.no_grad():
                if isinstance(protein_data, str):
                    # ESM2 models
                    prediction = self.model([protein_data])
                else:
                    # DoubleSG models
                    from torch_geometric.data import Batch
                    drug_batch = Batch.from_data_list([drug_data])
                    protein_batch = protein_data.unsqueeze(0)  # Add batch dimension
                    prediction = self.model(drug_batch, protein_batch)
                
                affinity = float(prediction.squeeze().cpu().numpy())
            
            # Calculate confidence (simplified)
            confidence = self._calculate_confidence(smiles, protein_sequence, affinity)
            
            prediction_time = time.time() - start_time
            self.prediction_times.append(prediction_time)
            
            return {
                'affinity': affinity,
                'confidence': confidence,
                'prediction_time': prediction_time,
                'smiles': smiles,
                'protein_sequence': protein_sequence[:50] + '...' if len(protein_sequence) > 50 else protein_sequence
            }
            
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            return {
                'affinity': None,
                'confidence': 0.0,
                'error': str(e),
                'prediction_time': time.time() - start_time
            }
    
    def predict_batch(self, drug_protein_pairs: List[Tuple[str, str]], 
                     batch_size: int = 32) -> List[Dict[str, Any]]:
        """Predict affinities for a batch of drug-protein pairs.
        
        Args:
            drug_protein_pairs: List of (SMILES, protein_sequence) tuples
            batch_size: Batch size for processing
            
        Returns:
            List of prediction dictionaries
        """
        if not self.is_loaded:
            self.load_model()
        
        results = []
        total_pairs = len(drug_protein_pairs)
        
        self.logger.info(f"Predicting {total_pairs} drug-protein pairs in batches of {batch_size}")
        
        for i in range(0, total_pairs, batch_size):
            batch_pairs = drug_protein_pairs[i:i + batch_size]
            batch_start_time = time.time()
            
            try:
                # Process batch
                batch_results = self._process_batch(batch_pairs)
                results.extend(batch_results)
                
                batch_time = time.time() - batch_start_time
                self.batch_sizes.append(len(batch_pairs))
                
                # Log progress
                processed = min(i + batch_size, total_pairs)
                self.logger.info(
                    f"Processed {processed}/{total_pairs} pairs "
                    f"({processed/total_pairs*100:.1f}%) in {batch_time:.2f}s"
                )
                
                # Clear GPU cache periodically
                if i % (batch_size * 10) == 0:
                    clear_gpu_cache()
                
            except Exception as e:
                self.logger.error(f"Batch processing failed for batch {i//batch_size + 1}: {e}")
                # Add error results for failed batch
                for smiles, protein_seq in batch_pairs:
                    results.append({
                        'affinity': None,
                        'confidence': 0.0,
                        'error': str(e),
                        'smiles': smiles,
                        'protein_sequence': protein_seq[:50] + '...' if len(protein_seq) > 50 else protein_seq
                    })
        
        self.logger.info(f"Batch prediction completed. Total results: {len(results)}")
        return results
    
    def _process_batch(self, batch_pairs: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
        """Process a single batch of drug-protein pairs.
        
        Args:
            batch_pairs: List of (SMILES, protein_sequence) tuples
            
        Returns:
            List of prediction results
        """
        batch_start_time = time.time()
        
        # Preprocess all inputs
        drug_data_list = []
        protein_data_list = []
        valid_indices = []
        
        for idx, (smiles, protein_seq) in enumerate(batch_pairs):
            drug_data = self.preprocess_drug(smiles)
            protein_data = self.preprocess_protein(protein_seq)
            
            if drug_data is not None and protein_data is not None:
                drug_data_list.append(drug_data)
                protein_data_list.append(protein_data)
                valid_indices.append(idx)
        
        results = [None] * len(batch_pairs)  # Initialize with None for all pairs
        
        if not drug_data_list:
            # No valid pairs in batch
            for idx, (smiles, protein_seq) in enumerate(batch_pairs):
                results[idx] = {
                    'affinity': None,
                    'confidence': 0.0,
                    'error': 'Preprocessing failed',
                    'smiles': smiles,
                    'protein_sequence': protein_seq[:50] + '...' if len(protein_seq) > 50 else protein_seq,
                    'prediction_time': 0.0
                }
            return results
        
        # Make batch predictions
        with torch.no_grad():
            if isinstance(protein_data_list[0], str):
                # ESM2 models
                predictions = self.model(protein_data_list)
            else:
                # DoubleSG models
                from torch_geometric.data import Batch
                drug_batch = Batch.from_data_list(drug_data_list)
                protein_batch = torch.stack(protein_data_list)
                predictions = self.model(drug_batch, protein_batch)
            
            # Convert predictions to list
            pred_values = predictions.squeeze().cpu().numpy()
            if pred_values.ndim == 0:  # Single prediction
                pred_values = [float(pred_values)]
            else:
                pred_values = pred_values.tolist()
        
        batch_time = time.time() - batch_start_time
        per_sample_time = batch_time / len(valid_indices) if valid_indices else 0
        
        # Create results for valid predictions
        for i, (pred_value, valid_idx) in enumerate(zip(pred_values, valid_indices)):
            smiles, protein_seq = batch_pairs[valid_idx]
            confidence = self._calculate_confidence(smiles, protein_seq, pred_value)
            
            results[valid_idx] = {
                'affinity': float(pred_value),
                'confidence': confidence,
                'prediction_time': per_sample_time,
                'smiles': smiles,
                'protein_sequence': protein_seq[:50] + '...' if len(protein_seq) > 50 else protein_seq
            }
        
        # Fill in None results for invalid pairs
        for idx in range(len(batch_pairs)):
            if results[idx] is None:
                smiles, protein_seq = batch_pairs[idx]
                results[idx] = {
                    'affinity': None,
                    'confidence': 0.0,
                    'error': 'Preprocessing failed',
                    'smiles': smiles,
                    'protein_sequence': protein_seq[:50] + '...' if len(protein_seq) > 50 else protein_seq,
                    'prediction_time': 0.0
                }
        
        return results
    
    def _calculate_confidence(self, smiles: str, protein_sequence: str, affinity: float) -> float:
        """Calculate prediction confidence score.
        
        Args:
            smiles: Drug SMILES string
            protein_sequence: Protein sequence
            affinity: Predicted affinity
            
        Returns:
            Confidence score (0-1)
        """
        # Simplified confidence calculation
        # In practice, this could use uncertainty quantification methods
        
        confidence = 0.5  # Base confidence
        
        # Adjust based on molecular properties
        try:
            mol_props = self.molecular_processor.calculate_molecular_properties(smiles)
            if mol_props.is_drug_like:
                confidence += 0.2
            
            # Adjust based on protein properties
            protein_props = self.protein_processor.calculate_properties(protein_sequence)
            if 100 <= protein_props.length <= 1000:  # Reasonable protein size
                confidence += 0.2
            
            # Adjust based on affinity range (assuming typical range 4-12)
            if 4.0 <= affinity <= 12.0:
                confidence += 0.1
            
        except Exception:
            pass  # Use base confidence if property calculation fails
        
        return min(1.0, confidence)
    
    @contextmanager
    def prediction_context(self):
        """Context manager for prediction operations."""
        start_memory = log_memory_usage(self.logger, "Before prediction")
        start_time = time.time()
        
        try:
            yield
        finally:
            end_time = time.time() - start_time
            end_memory = log_memory_usage(self.logger, "After prediction")
            
            self.logger.info(f"Prediction completed in {end_time:.2f}s")
            if torch.cuda.is_available():
                memory_used = end_memory.get('allocated_gb', 0) - start_memory.get('allocated_gb', 0)
                self.logger.info(f"Memory used: {memory_used:.3f} GB")
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics.
        
        Returns:
            Performance statistics dictionary
        """
        if not self.prediction_times:
            return {}
        
        return {
            'total_predictions': len(self.prediction_times),
            'avg_prediction_time': np.mean(self.prediction_times),
            'min_prediction_time': np.min(self.prediction_times),
            'max_prediction_time': np.max(self.prediction_times),
            'total_time': np.sum(self.prediction_times),
            'predictions_per_second': len(self.prediction_times) / np.sum(self.prediction_times),
            'avg_batch_size': np.mean(self.batch_sizes) if self.batch_sizes else 1
        }
    
    def save_predictions(self, predictions: List[Dict[str, Any]], 
                        output_path: str, format: str = 'csv'):
        """Save predictions to file.
        
        Args:
            predictions: List of prediction dictionaries
            output_path: Output file path
            format: Output format ('csv', 'json', 'xlsx')
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format.lower() == 'csv':
            df = pd.DataFrame(predictions)
            df.to_csv(output_path, index=False)
        elif format.lower() == 'json':
            import json
            with open(output_path, 'w') as f:
                json.dump(predictions, f, indent=2)
        elif format.lower() == 'xlsx':
            df = pd.DataFrame(predictions)
            df.to_excel(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self.logger.info(f"Predictions saved to {output_path}")
    
    def __del__(self):
        """Cleanup on deletion."""
        if hasattr(self, 'model') and self.model is not None:
            del self.model
        clear_gpu_cache()
