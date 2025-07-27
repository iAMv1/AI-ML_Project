"""
Utility functions for drug generation module.
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski
from rdkit.Chem.rdMolDescriptors import CalcNumRotatableBonds, CalcTPSA
import logging


def calculate_generation_metrics(generated_smiles: List[str], 
                               reference_smiles: List[str] = None) -> Dict[str, float]:
    """Calculate metrics for generated molecules.
    
    Args:
        generated_smiles: List of generated SMILES
        reference_smiles: Optional reference set for comparison
        
    Returns:
        Dictionary of generation metrics
    """
    metrics = {}
    
    # Validity
    valid_count = 0
    valid_molecules = []
    
    for smiles in generated_smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            valid_count += 1
            valid_molecules.append(smiles)
    
    metrics['validity'] = valid_count / len(generated_smiles) if generated_smiles else 0.0
    
    if not valid_molecules:
        return metrics
    
    # Uniqueness
    unique_molecules = list(set(valid_molecules))
    metrics['uniqueness'] = len(unique_molecules) / len(valid_molecules)
    
    # Drug-likeness (Lipinski's rule of five)
    drug_like_count = 0
    for smiles in unique_molecules:
        if is_drug_like(smiles):
            drug_like_count += 1
    
    metrics['drug_likeness'] = drug_like_count / len(unique_molecules)
    
    # Diversity (internal)
    metrics['diversity'] = calculate_internal_diversity(unique_molecules)
    
    # Novelty (if reference provided)
    if reference_smiles:
        metrics['novelty'] = calculate_novelty(unique_molecules, reference_smiles)
    
    return metrics


def is_drug_like(smiles: str) -> bool:
    """Check if molecule satisfies Lipinski's rule of five.
    
    Args:
        smiles: SMILES string
        
    Returns:
        True if drug-like
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False
        
        mw = Descriptors.ExactMolWt(mol)
        logp = Crippen.MolLogP(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
        
        return (mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10)
    except:
        return False


def calculate_internal_diversity(smiles_list: List[str]) -> float:
    """Calculate internal diversity using Tanimoto distance.
    
    Args:
        smiles_list: List of SMILES strings
        
    Returns:
        Average Tanimoto distance
    """
    if len(smiles_list) < 2:
        return 0.0
    
    from rdkit.Chem import rdMolDescriptors
    from rdkit import DataStructs
    
    fingerprints = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
            fingerprints.append(fp)
    
    if len(fingerprints) < 2:
        return 0.0
    
    distances = []
    for i in range(len(fingerprints)):
        for j in range(i + 1, len(fingerprints)):
            sim = DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[j])
            distances.append(1 - sim)  # Distance = 1 - similarity
    
    return np.mean(distances)


def calculate_novelty(generated_smiles: List[str], reference_smiles: List[str]) -> float:
    """Calculate novelty compared to reference set.
    
    Args:
        generated_smiles: Generated molecules
        reference_smiles: Reference training set
        
    Returns:
        Fraction of novel molecules
    """
    reference_set = set(reference_smiles)
    novel_count = 0
    
    for smiles in generated_smiles:
        if smiles not in reference_set:
            novel_count += 1
    
    return novel_count / len(generated_smiles) if generated_smiles else 0.0


def filter_generated_molecules(smiles_list: List[str], 
                             filter_invalid: bool = True,
                             filter_non_drug_like: bool = True,
                             min_similarity: float = 0.3) -> List[str]:
    """Filter generated molecules based on various criteria.
    
    Args:
        smiles_list: List of generated SMILES
        filter_invalid: Remove invalid SMILES
        filter_non_drug_like: Remove non-drug-like molecules
        min_similarity: Minimum diversity threshold
        
    Returns:
        Filtered list of SMILES
    """
    filtered = []
    
    for smiles in smiles_list:
        # Validity check
        if filter_invalid:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
        
        # Drug-likeness check
        if filter_non_drug_like:
            if not is_drug_like(smiles):
                continue
        
        # Diversity check (against already filtered molecules)
        if min_similarity > 0 and filtered:
            if is_too_similar(smiles, filtered, min_similarity):
                continue
        
        filtered.append(smiles)
    
    return filtered


def is_too_similar(smiles: str, reference_smiles: List[str], 
                   threshold: float = 0.7) -> bool:
    """Check if molecule is too similar to reference set.
    
    Args:
        smiles: SMILES to check
        reference_smiles: Reference molecules
        threshold: Similarity threshold
        
    Returns:
        True if too similar
    """
    from rdkit.Chem import rdMolDescriptors
    from rdkit import DataStructs
    
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return True
        
        fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
        
        for ref_smiles in reference_smiles:
            ref_mol = Chem.MolFromSmiles(ref_smiles)
            if ref_mol:
                ref_fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=1024)
                similarity = DataStructs.TanimotoSimilarity(fp, ref_fp)
                
                if similarity > threshold:
                    return True
        
        return False
    except:
        return True


def optimize_molecule_properties(smiles: str, 
                                target_properties: Dict[str, float],
                                optimization_steps: int = 10) -> str:
    """Optimize molecule properties using simple mutation.
    
    Args:
        smiles: Starting SMILES
        target_properties: Target property values
        optimization_steps: Number of optimization steps
        
    Returns:
        Optimized SMILES
    """
    # This is a simplified placeholder for molecule optimization
    # In practice, you would use more sophisticated methods like:
    # - Genetic algorithms
    # - Reinforcement learning
    # - Bayesian optimization
    
    best_smiles = smiles
    best_score = calculate_property_score(smiles, target_properties)
    
    for _ in range(optimization_steps):
        # Simple mutation (placeholder)
        mutated_smiles = mutate_molecule(best_smiles)
        
        if mutated_smiles:
            score = calculate_property_score(mutated_smiles, target_properties)
            if score > best_score:
                best_smiles = mutated_smiles
                best_score = score
    
    return best_smiles


def mutate_molecule(smiles: str) -> Optional[str]:
    """Simple molecule mutation (placeholder).
    
    Args:
        smiles: Input SMILES
        
    Returns:
        Mutated SMILES or None
    """
    # This is a simplified placeholder
    # Real implementation would use chemical knowledge
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Return original for now (placeholder)
        return smiles
    except:
        return None


def calculate_property_score(smiles: str, target_properties: Dict[str, float]) -> float:
    """Calculate how close molecule properties are to targets.
    
    Args:
        smiles: SMILES string
        target_properties: Target property values
        
    Returns:
        Property score (higher is better)
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return 0.0
        
        score = 0.0
        count = 0
        
        for prop_name, target_value in target_properties.items():
            if prop_name == 'molecular_weight':
                actual_value = Descriptors.ExactMolWt(mol)
            elif prop_name == 'logp':
                actual_value = Crippen.MolLogP(mol)
            elif prop_name == 'tpsa':
                actual_value = CalcTPSA(mol)
            elif prop_name == 'rotatable_bonds':
                actual_value = CalcNumRotatableBonds(mol)
            else:
                continue
            
            # Calculate normalized difference
            diff = abs(actual_value - target_value) / max(abs(target_value), 1.0)
            score += max(0, 1 - diff)  # Score decreases with difference
            count += 1
        
        return score / count if count > 0 else 0.0
    except:
        return 0.0
