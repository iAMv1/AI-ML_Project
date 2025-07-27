"""
Drug Generation Framework for Enhanced DTA Project
Unified interface for different drug generation approaches.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Optional, Union, Tuple
import logging
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from .molecular_vae import MolecularVAE
from .gan_generator import MolecularGAN
from ..utils.molecular import MolecularProcessor, validate_drug_molecule
from ..utils.protein import ProteinProcessor
from ..inference.predictor import DTAPredictor


class DrugGenerator:
    """Unified drug generation interface."""
    
    def __init__(self, config: Dict, method: str = 'vae'):
        """Initialize drug generator.
        
        Args:
            config: Generation configuration
            method: Generation method ('vae', 'gan', 'transformer')
        """
        self.config = config
        self.method = method
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = logging.getLogger(__name__)
        
        # Initialize molecular processor
        self.mol_processor = MolecularProcessor()
        
        # Initialize generation model
        self._setup_generator()
        
        # Post-processing parameters
        self.drug_likeness_filter = config.get('post_processing', {}).get('drug_likeness_filter', True)
        self.diversity_threshold = config.get('post_processing', {}).get('diversity_threshold', 0.3)
        
    def _setup_generator(self):
        """Setup the generation model based on method."""
        if self.method == 'vae':
            self.generator = MolecularVAE(self.config.get('molecular_vae', {}))
        elif self.method == 'gan':
            self.generator = MolecularGAN(self.config.get('molecular_gan', {}))
        else:
            raise ValueError(f"Unknown generation method: {self.method}")
        
        self.generator.to(self.device)
    
    def generate_molecules(self, num_molecules: int, 
                          temperature: float = 0.8,
                          filter_invalid: bool = True) -> List[str]:
        """Generate novel drug molecules.
        
        Args:
            num_molecules: Number of molecules to generate
            temperature: Sampling temperature
            filter_invalid: Whether to filter invalid SMILES
            
        Returns:
            List of generated SMILES strings
        """
        self.logger.info(f"Generating {num_molecules} molecules using {self.method}")
        
        generated_smiles = []
        attempts = 0
        max_attempts = num_molecules * 10  # Safety limit
        
        while len(generated_smiles) < num_molecules and attempts < max_attempts:
            batch_size = min(32, num_molecules - len(generated_smiles))
            
            # Generate batch
            if self.method == 'vae':
                batch_smiles = self._generate_vae_batch(batch_size, temperature)
            elif self.method == 'gan':
                batch_smiles = self._generate_gan_batch(batch_size)
            
            # Filter and validate
            for smiles in batch_smiles:
                if self._is_valid_molecule(smiles, filter_invalid):
                    generated_smiles.append(smiles)
                
                if len(generated_smiles) >= num_molecules:
                    break
            
            attempts += batch_size
        
        self.logger.info(f"Generated {len(generated_smiles)} valid molecules in {attempts} attempts")
        return generated_smiles[:num_molecules]
    
    def _generate_vae_batch(self, batch_size: int, temperature: float) -> List[str]:
        """Generate molecules using VAE."""
        with torch.no_grad():
            # Sample from latent space
            latent_dim = self.generator.latent_dim
            z = torch.randn(batch_size, latent_dim, device=self.device) * temperature
            
            # Decode to SMILES
            decoded = self.generator.decode(z)
            smiles_list = self.generator.tensor_to_smiles(decoded)
            
            return smiles_list
    
    def _generate_gan_batch(self, batch_size: int) -> List[str]:
        """Generate molecules using GAN."""
        with torch.no_grad():
            # Sample noise
            noise_dim = self.generator.generator.input_dim
            noise = torch.randn(batch_size, noise_dim, device=self.device)
            
            # Generate
            generated = self.generator.generator(noise)
            smiles_list = self.generator.tensor_to_smiles(generated)
            
            return smiles_list
    
    def _is_valid_molecule(self, smiles: str, filter_invalid: bool = True) -> bool:
        """Check if generated molecule is valid."""
        if not smiles or smiles == '':
            return False
        
        # Basic SMILES validation
        mol = self.mol_processor.smiles_to_mol(smiles)
        if mol is None:
            return False
        
        if not filter_invalid:
            return True
        
        # Drug-likeness filter
        if self.drug_likeness_filter:
            if not validate_drug_molecule(smiles):
                return False
        
        return True
    
    def calculate_diversity(self, smiles_list: List[str]) -> float:
        """Calculate molecular diversity using Tanimoto distance."""
        if len(smiles_list) < 2:
            return 0.0
        
        from rdkit.Chem import rdMolDescriptors
        from rdkit import DataStructs
        
        fingerprints = []
        for smiles in smiles_list:
            mol = self.mol_processor.smiles_to_mol(smiles)
            if mol:
                fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
                fingerprints.append(fp)
        
        if len(fingerprints) < 2:
            return 0.0
        
        # Calculate pairwise Tanimoto similarities
        similarities = []
        for i in range(len(fingerprints)):
            for j in range(i + 1, len(fingerprints)):
                sim = DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[j])
                similarities.append(sim)
        
        # Diversity = 1 - average similarity
        avg_similarity = np.mean(similarities)
        return 1.0 - avg_similarity
    
    def optimize_for_target(self, target_protein: str, 
                           num_iterations: int = 10,
                           population_size: int = 100,
                           dta_predictor: Optional[DTAPredictor] = None) -> List[Tuple[str, float]]:
        """Optimize molecules for specific target protein.
        
        Args:
            target_protein: Target protein sequence
            num_iterations: Number of optimization iterations
            population_size: Population size for each iteration
            dta_predictor: DTA predictor for affinity estimation
            
        Returns:
            List of (SMILES, predicted_affinity) tuples
        """
        if dta_predictor is None:
            raise ValueError("DTA predictor required for target optimization")
        
        self.logger.info(f"Optimizing molecules for target protein (length: {len(target_protein)})")
        
        best_molecules = []
        
        for iteration in range(num_iterations):
            # Generate candidate molecules
            candidates = self.generate_molecules(population_size)
            
            # Predict affinities
            affinities = []
            for smiles in candidates:
                try:
                    result = dta_predictor.predict_single(smiles, target_protein)
                    affinity = result.get('affinity', 0.0)
                    affinities.append(affinity)
                except:
                    affinities.append(0.0)
            
            # Select top performers
            molecule_scores = list(zip(candidates, affinities))
            molecule_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Add to best molecules
            top_10 = molecule_scores[:10]
            best_molecules.extend(top_10)
            
            # Update generation parameters based on good performers
            if iteration < num_iterations - 1:
                self._update_generation_bias(top_10)
            
            self.logger.info(f"Iteration {iteration + 1}: Best affinity = {molecule_scores[0][1]:.3f}")
        
        # Return unique best molecules
        unique_molecules = {}
        for smiles, affinity in best_molecules:
            if smiles not in unique_molecules or affinity > unique_molecules[smiles]:
                unique_molecules[smiles] = affinity
        
        final_results = [(smiles, affinity) for smiles, affinity in unique_molecules.items()]
        final_results.sort(key=lambda x: x[1], reverse=True)
        
        return final_results[:50]  # Return top 50
    
    def _update_generation_bias(self, good_molecules: List[Tuple[str, float]]):
        """Update generation model based on good performing molecules."""
        # This would update the generation model to bias towards good molecules
        # Implementation depends on the specific generation method
        pass
    
    def save_generator(self, save_path: str):
        """Save the trained generator."""
        torch.save({
            'generator_state': self.generator.state_dict(),
            'config': self.config,
            'method': self.method
        }, save_path)
        
        self.logger.info(f"Generator saved to {save_path}")
    
    def load_generator(self, load_path: str):
        """Load a trained generator."""
        checkpoint = torch.load(load_path, map_location=self.device)
        
        self.config = checkpoint['config']
        self.method = checkpoint['method']
        
        self._setup_generator()
        self.generator.load_state_dict(checkpoint['generator_state'])
        
        self.logger.info(f"Generator loaded from {load_path}")


class ConditionalDrugGenerator(DrugGenerator):
    """Drug generator conditioned on target protein properties."""
    
    def __init__(self, config: Dict, method: str = 'vae'):
        """Initialize conditional drug generator."""
        super().__init__(config, method)
        
        # Setup protein encoder for conditioning
        self.protein_processor = ProteinProcessor()
        self.use_protein_conditioning = config.get('conditional_generation', {}).get('use_protein_conditioning', True)
        
        if self.use_protein_conditioning:
            self._setup_protein_encoder()
    
    def _setup_protein_encoder(self):
        """Setup protein encoder for conditioning."""
        # Simple protein encoder (could be replaced with ESM2)
        protein_dim = self.config.get('conditional_generation', {}).get('protein_encoder_dim', 1280)
        fusion_dim = self.config.get('conditional_generation', {}).get('condition_fusion_dim', 128)
        
        self.protein_encoder = nn.Sequential(
            nn.Linear(26, 128),  # amino acid one-hot to hidden
            nn.ReLU(),
            nn.Linear(128, fusion_dim)
        )
        
        # Modify generator to accept conditioning
        self._modify_generator_for_conditioning(fusion_dim)
    
    def _modify_generator_for_conditioning(self, condition_dim: int):
        """Modify generator architecture to accept protein conditioning."""
        # This would modify the generator architecture
        # Implementation depends on the specific generator type
        pass
    
    def generate_for_target(self, target_protein: str, 
                           num_molecules: int,
                           temperature: float = 0.8) -> List[str]:
        """Generate molecules specifically for a target protein.
        
        Args:
            target_protein: Target protein sequence
            num_molecules: Number of molecules to generate
            temperature: Sampling temperature
            
        Returns:
            List of generated SMILES strings
        """
        if not self.use_protein_conditioning:
            return self.generate_molecules(num_molecules, temperature)
        
        # Encode protein
        protein_encoding = self._encode_protein(target_protein)
        
        # Generate conditioned molecules
        return self._generate_conditioned_molecules(
            protein_encoding, num_molecules, temperature
        )
    
    def _encode_protein(self, protein_sequence: str) -> torch.Tensor:
        """Encode protein sequence for conditioning."""
        # Simple one-hot encoding (could be replaced with ESM2 embeddings)
        encoded_seq = self.protein_processor.encode_sequence(protein_sequence, method='onehot')
        
        # Average pooling over sequence length
        pooled = torch.mean(encoded_seq, dim=0)  # [num_features]
        
        # Pass through protein encoder
        with torch.no_grad():
            protein_emb = self.protein_encoder(pooled.unsqueeze(0))  # [1, fusion_dim]
        
        return protein_emb
    
    def _generate_conditioned_molecules(self, protein_encoding: torch.Tensor,
                                       num_molecules: int, 
                                       temperature: float) -> List[str]:
        """Generate molecules conditioned on protein encoding."""
        # Implementation would depend on how conditioning is integrated
        # For now, fall back to unconditional generation
        return self.generate_molecules(num_molecules, temperature)
