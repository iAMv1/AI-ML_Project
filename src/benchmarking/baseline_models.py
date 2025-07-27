"""
Baseline DTA Models for Comparison
Implementation of standard DTA prediction methods for benchmarking.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
import logging


class SimpleMLBaseline:
    """Simple ML baseline using molecular descriptors + protein features."""
    
    def __init__(self, model_type: str = 'rf'):
        """Initialize baseline model.
        
        Args:
            model_type: Type of ML model ('rf', 'svm', 'ridge')
        """
        self.model_type = model_type
        self.logger = logging.getLogger(__name__)
        
        if model_type == 'rf':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        elif model_type == 'svm':
            self.model = SVR(kernel='rbf', gamma='scale')
        elif model_type == 'ridge':
            self.model = Ridge(alpha=1.0)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def prepare_features(self, smiles_list: List[str], protein_sequences: List[str]) -> np.ndarray:
        """Prepare features for ML models.
        
        Args:
            smiles_list: List of SMILES strings
            protein_sequences: List of protein sequences
            
        Returns:
            Feature matrix
        """
        from ..utils.molecular import calculate_molecular_properties
        from ..utils.protein import calculate_protein_properties
        
        features = []
        
        for smiles, protein_seq in zip(smiles_list, protein_sequences):
            # Molecular features
            try:
                mol_props = calculate_molecular_properties(smiles)
                mol_features = [
                    mol_props.get('molecular_weight', 0),
                    mol_props.get('logp', 0),
                    mol_props.get('hbd', 0),
                    mol_props.get('hba', 0),
                    mol_props.get('tpsa', 0),
                    mol_props.get('rotatable_bonds', 0),
                    mol_props.get('aromatic_rings', 0),
                    mol_props.get('heavy_atom_count', 0),
                    mol_props.get('qed', 0)
                ]
            except:
                mol_features = [0.0] * 9
            
            # Protein features
            try:
                prot_props = calculate_protein_properties(protein_seq)
                prot_features = [
                    prot_props.get('length', 0),
                    prot_props.get('molecular_weight', 0),
                    prot_props.get('charge', 0),
                    prot_props.get('hydrophobicity', 0),
                    prot_props.get('helix_content', 0),
                    prot_props.get('sheet_content', 0),
                    prot_props.get('coil_content', 0)
                ]
            except:
                prot_features = [0.0] * 7
            
            # Combine features
            combined_features = mol_features + prot_features
            features.append(combined_features)
        
        return np.array(features)
    
    def fit(self, smiles_list: List[str], protein_sequences: List[str], affinities: List[float]):
        """Train the baseline model.
        
        Args:
            smiles_list: Training SMILES
            protein_sequences: Training protein sequences
            affinities: Training affinities
        """
        features = self.prepare_features(smiles_list, protein_sequences)
        self.model.fit(features, affinities)
        self.logger.info(f"Baseline model ({self.model_type}) trained on {len(features)} samples")
    
    def predict(self, smiles_list: List[str], protein_sequences: List[str]) -> List[float]:
        """Make predictions.
        
        Args:
            smiles_list: SMILES for prediction
            protein_sequences: Protein sequences for prediction
            
        Returns:
            Predicted affinities
        """
        features = self.prepare_features(smiles_list, protein_sequences)
        predictions = self.model.predict(features)
        return predictions.tolist()


class SimpleNeuralBaseline(nn.Module):
    """Simple neural network baseline."""
    
    def __init__(self, config: Dict):
        """Initialize neural baseline.
        
        Args:
            config: Model configuration
        """
        super().__init__()
        self.config = config
        
        # Network parameters
        self.mol_feature_dim = config.get('mol_feature_dim', 1024)  # Morgan fingerprint
        self.prot_feature_dim = config.get('prot_feature_dim', 100)  # Simple features
        self.hidden_dim = config.get('hidden_dim', 256)
        
        # Molecular branch
        self.mol_branch = nn.Sequential(
            nn.Linear(self.mol_feature_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU()
        )
        
        # Protein branch
        self.prot_branch = nn.Sequential(
            nn.Linear(self.prot_feature_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU()
        )
        
        # Combined predictor
        self.predictor = nn.Sequential(
            nn.Linear(self.hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1)
        )
    
    def prepare_molecular_features(self, smiles_list: List[str]) -> torch.Tensor:
        """Prepare molecular fingerprint features."""
        from ..utils.molecular import generate_molecular_fingerprints
        
        features = []
        for smiles in smiles_list:
            try:
                fp = generate_molecular_fingerprints(smiles, fp_type='morgan', nbits=self.mol_feature_dim)
                if fp is not None:
                    features.append(fp)
                else:
                    features.append(np.zeros(self.mol_feature_dim))
            except:
                features.append(np.zeros(self.mol_feature_dim))
        
        return torch.tensor(np.array(features), dtype=torch.float32)
    
    def prepare_protein_features(self, protein_sequences: List[str]) -> torch.Tensor:
        """Prepare simple protein features."""
        from ..utils.protein import calculate_protein_properties
        
        features = []
        for seq in protein_sequences:
            try:
                props = calculate_protein_properties(seq)
                
                # Simple features
                feat = [
                    props.get('length', 0) / 1000.0,  # Normalize
                    props.get('molecular_weight', 0) / 100000.0,
                    props.get('charge', 0) / 10.0,
                    props.get('hydrophobicity', 0),
                    props.get('helix_content', 0),
                    props.get('sheet_content', 0),
                    props.get('coil_content', 0)
                ]
                
                # Amino acid composition
                aa_counts = {aa: seq.count(aa) / len(seq) for aa in 'ACDEFGHIKLMNPQRSTVWY'}
                feat.extend([aa_counts.get(aa, 0) for aa in 'ACDEFGHIKLMNPQRSTVWY'])
                
                # Pad to desired dimension
                while len(feat) < self.prot_feature_dim:
                    feat.append(0.0)
                feat = feat[:self.prot_feature_dim]
                
                features.append(feat)
            except:
                features.append([0.0] * self.prot_feature_dim)
        
        return torch.tensor(features, dtype=torch.float32)
    
    def forward(self, smiles_list: List[str], protein_sequences: List[str]) -> torch.Tensor:
        """Forward pass.
        
        Args:
            smiles_list: SMILES strings
            protein_sequences: Protein sequences
            
        Returns:
            Predicted affinities
        """
        # Prepare features
        mol_features = self.prepare_molecular_features(smiles_list)
        prot_features = self.prepare_protein_features(protein_sequences)
        
        # Move to device
        device = next(self.parameters()).device
        mol_features = mol_features.to(device)
        prot_features = prot_features.to(device)
        
        # Process through branches
        mol_emb = self.mol_branch(mol_features)
        prot_emb = self.prot_branch(prot_features)
        
        # Combine and predict
        combined = torch.cat([mol_emb, prot_emb], dim=1)
        prediction = self.predictor(combined)
        
        return prediction


class BaselineModels:
    """Collection of baseline models for benchmarking."""
    
    def __init__(self):
        """Initialize baseline models collection."""
        self.models = {}
        self.logger = logging.getLogger(__name__)
    
    def create_all_baselines(self, config: Dict) -> Dict[str, any]:
        """Create all baseline models.
        
        Args:
            config: Configuration for models
            
        Returns:
            Dictionary of baseline models
        """
        baselines = {}
        
        # ML baselines
        baselines['random_forest'] = SimpleMLBaseline('rf')
        baselines['svm'] = SimpleMLBaseline('svm')
        baselines['ridge'] = SimpleMLBaseline('ridge')
        
        # Neural baseline
        baselines['simple_neural'] = SimpleNeuralBaseline(config.get('simple_neural', {}))
        
        self.models = baselines
        self.logger.info(f"Created {len(baselines)} baseline models")
        
        return baselines
    
    def get_model_info(self) -> Dict[str, Dict]:
        """Get information about all baseline models.
        
        Returns:
            Dictionary with model information
        """
        info = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'model_type'):
                info[name] = {
                    'type': 'ML',
                    'algorithm': model.model_type,
                    'parameters': getattr(model.model, 'get_params', lambda: {})()
                }
            elif isinstance(model, nn.Module):
                total_params = sum(p.numel() for p in model.parameters())
                info[name] = {
                    'type': 'Neural',
                    'parameters': total_params,
                    'architecture': str(model)
                }
        
        return info
