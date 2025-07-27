"""
Data utility functions for Enhanced DTA Project
Molecular and protein processing utilities.
"""

import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
from torch_geometric.data import Data
import numpy as np
from typing import Optional, List, Dict, Tuple, Union
import logging
import re


class MolecularUtils:
    """Utilities for molecular data processing."""
    
    @staticmethod
    def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
        """Convert SMILES string to RDKit molecule.
        
        Args:
            smiles: SMILES string
            
        Returns:
            RDKit molecule object or None if invalid
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                # Sanitize molecule
                Chem.SanitizeMol(mol)
            return mol
        except Exception:
            return None
    
    @staticmethod
    def mol_to_graph(mol: Chem.Mol, add_hydrogens: bool = False) -> Optional[Data]:
        """Convert RDKit molecule to PyTorch Geometric graph.
        
        Args:
            mol: RDKit molecule
            add_hydrogens: Whether to add hydrogen atoms
            
        Returns:
            PyTorch Geometric Data object
        """
        if mol is None:
            return None
        
        try:
            if add_hydrogens:
                mol = Chem.AddHs(mol)
            
            # Atom features
            atom_features = []
            for atom in mol.GetAtoms():
                features = MolecularUtils._get_atom_features(atom)
                atom_features.append(features)
            
            # Bond features and connectivity
            edge_indices = []
            edge_features = []
            
            for bond in mol.GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()
                
                bond_features = MolecularUtils._get_bond_features(bond)
                
                # Add both directions for undirected graph
                edge_indices.extend([[i, j], [j, i]])
                edge_features.extend([bond_features, bond_features])
            
            # Convert to tensors
            x = torch.tensor(atom_features, dtype=torch.float32)
            
            if edge_indices:
                edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
                edge_attr = torch.tensor(edge_features, dtype=torch.float32)
            else:
                # Handle molecules with no bonds
                edge_index = torch.empty((2, 0), dtype=torch.long)
                edge_attr = torch.empty((0, len(edge_features[0]) if edge_features else 4), dtype=torch.float32)
            
            return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
            
        except Exception as e:
            logging.getLogger(__name__).warning(f"Failed to convert molecule to graph: {e}")
            return None
    
    @staticmethod
    def _get_atom_features(atom: Chem.Atom) -> List[float]:
        """Extract features from an atom.
        
        Args:
            atom: RDKit atom object
            
        Returns:
            List of atom features
        """
        return [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            atom.GetHybridization().real,
            int(atom.GetIsAromatic()),
            atom.GetNumRadicalElectrons(),
            atom.GetTotalNumHs(),
            int(atom.IsInRing()),
            atom.GetMass(),
            # Additional features
            int(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED),
            atom.GetTotalValence(),
            # Pad to desired length (e.g., 78 for compatibility)
        ] + [0.0] * (78 - 11)  # Pad to 78 features
    
    @staticmethod
    def _get_bond_features(bond: Chem.Bond) -> List[float]:
        """Extract features from a bond.
        
        Args:
            bond: RDKit bond object
            
        Returns:
            List of bond features
        """
        return [
            bond.GetBondTypeAsDouble(),
            int(bond.GetIsAromatic()),
            int(bond.IsInRing()),
            int(bond.GetStereo() != Chem.BondStereo.STEREONONE)
        ]
    
    @staticmethod
    def calculate_molecular_descriptors(mol: Union[Chem.Mol, str]) -> Dict[str, float]:
        """Calculate molecular descriptors.
        
        Args:
            mol: RDKit molecule or SMILES string
            
        Returns:
            Dictionary of molecular descriptors
        """
        if isinstance(mol, str):
            mol = MolecularUtils.smiles_to_mol(mol)
        
        if mol is None:
            return {}
        
        try:
            descriptors = {
                'mw': Descriptors.MolWt(mol),
                'logp': Descriptors.MolLogP(mol),
                'hbd': Descriptors.NumHDonors(mol),
                'hba': Descriptors.NumHAcceptors(mol),
                'rotatable_bonds': Descriptors.NumRotatableBonds(mol),
                'aromatic_rings': Descriptors.NumAromaticRings(mol),
                'tpsa': Descriptors.TPSA(mol),
                'heavy_atoms': mol.GetNumHeavyAtoms(),
                'formal_charge': Chem.rdmolops.GetFormalCharge(mol),
                'rings': mol.GetRingInfo().NumRings(),
                'qed': Descriptors.qed(mol)
            }
            
            # Morgan fingerprint
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
            descriptors['morgan_fp'] = np.array(fp)
            
            return descriptors
            
        except Exception as e:
            logging.getLogger(__name__).warning(f"Failed to calculate descriptors: {e}")
            return {}
    
    @staticmethod
    def validate_smiles(smiles: str) -> bool:
        """Validate SMILES string.
        
        Args:
            smiles: SMILES string to validate
            
        Returns:
            True if valid SMILES
        """
        mol = MolecularUtils.smiles_to_mol(smiles)
        return mol is not None
    
    @staticmethod
    def standardize_smiles(smiles: str) -> Optional[str]:
        """Standardize SMILES string.
        
        Args:
            smiles: Input SMILES string
            
        Returns:
            Standardized SMILES string or None if invalid
        """
        mol = MolecularUtils.smiles_to_mol(smiles)
        if mol is None:
            return None
        
        try:
            # Remove stereochemistry and standardize
            Chem.RemoveStereochemistry(mol)
            return Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            return None


class ProteinUtils:
    """Utilities for protein data processing."""
    
    # Standard amino acid mapping
    AA_TO_IDX = {
        'A': 1, 'R': 2, 'N': 3, 'D': 4, 'C': 5, 'Q': 6, 'E': 7, 'G': 8,
        'H': 9, 'I': 10, 'L': 11, 'K': 12, 'M': 13, 'F': 14, 'P': 15,
        'S': 16, 'T': 17, 'W': 18, 'Y': 19, 'V': 20, 'X': 21, 'U': 22,
        'B': 23, 'Z': 24, 'O': 25
    }
    
    IDX_TO_AA = {v: k for k, v in AA_TO_IDX.items()}
    
    @staticmethod
    def validate_protein_sequence(sequence: str) -> bool:
        """Validate protein sequence.
        
        Args:
            sequence: Protein sequence string
            
        Returns:
            True if valid protein sequence
        """
        # Check if all characters are valid amino acids
        valid_chars = set(ProteinUtils.AA_TO_IDX.keys())
        sequence_chars = set(sequence.upper())
        
        return sequence_chars.issubset(valid_chars)
    
    @staticmethod
    def clean_protein_sequence(sequence: str) -> str:
        """Clean protein sequence by removing invalid characters.
        
        Args:
            sequence: Input protein sequence
            
        Returns:
            Cleaned protein sequence
        """
        # Remove whitespace and convert to uppercase
        sequence = sequence.strip().upper()
        
        # Remove invalid characters
        valid_chars = set(ProteinUtils.AA_TO_IDX.keys())
        cleaned = ''.join(char for char in sequence if char in valid_chars)
        
        return cleaned
    
    @staticmethod
    def encode_protein_sequence(sequence: str, max_length: int = 1000) -> torch.Tensor:
        """Encode protein sequence to numerical representation.
        
        Args:
            sequence: Protein sequence string
            max_length: Maximum sequence length
            
        Returns:
            Encoded sequence tensor [max_length, num_features]
        """
        sequence = ProteinUtils.clean_protein_sequence(sequence)
        
        # Convert to indices
        sequence_indices = [ProteinUtils.AA_TO_IDX.get(aa, 0) for aa in sequence]
        
        # Pad or truncate
        if len(sequence_indices) > max_length:
            sequence_indices = sequence_indices[:max_length]
        else:
            sequence_indices.extend([0] * (max_length - len(sequence_indices)))
        
        # Convert to one-hot encoding
        num_features = len(ProteinUtils.AA_TO_IDX) + 1  # +1 for padding
        encoding = torch.zeros(max_length, num_features)
        
        for i, idx in enumerate(sequence_indices):
            if idx > 0:
                encoding[i, idx] = 1.0
        
        return encoding
    
    @staticmethod
    def calculate_protein_properties(sequence: str) -> Dict[str, float]:
        """Calculate basic protein properties.
        
        Args:
            sequence: Protein sequence string
            
        Returns:
            Dictionary of protein properties
        """
        sequence = ProteinUtils.clean_protein_sequence(sequence)
        
        if not sequence:
            return {}
        
        # Amino acid composition
        aa_counts = {aa: sequence.count(aa) for aa in ProteinUtils.AA_TO_IDX.keys()}
        aa_freqs = {aa: count / len(sequence) for aa, count in aa_counts.items()}
        
        # Basic properties
        properties = {
            'length': len(sequence),
            'molecular_weight': sum(ProteinUtils._get_aa_weight(aa) for aa in sequence),
            'hydrophobic_residues': sum(1 for aa in sequence if aa in 'AILVFPWYM'),
            'polar_residues': sum(1 for aa in sequence if aa in 'NQST'),
            'charged_residues': sum(1 for aa in sequence if aa in 'DEKRHC'),
            'aromatic_residues': sum(1 for aa in sequence if aa in 'FWY'),
            'cysteine_count': sequence.count('C'),
            'proline_count': sequence.count('P'),
        }
        
        # Add amino acid frequencies
        properties.update({f'freq_{aa}': freq for aa, freq in aa_freqs.items()})
        
        return properties
    
    @staticmethod
    def _get_aa_weight(aa: str) -> float:
        """Get molecular weight of amino acid.
        
        Args:
            aa: Single letter amino acid code
            
        Returns:
            Molecular weight in Da
        """
        weights = {
            'A': 89.09, 'R': 174.20, 'N': 132.12, 'D': 133.10, 'C': 121.15,
            'Q': 146.15, 'E': 147.13, 'G': 75.07, 'H': 155.16, 'I': 131.17,
            'L': 131.17, 'K': 146.19, 'M': 149.21, 'F': 165.19, 'P': 115.13,
            'S': 105.09, 'T': 119.12, 'W': 204.23, 'Y': 181.19, 'V': 117.15
        }
        return weights.get(aa, 0.0)
    
    @staticmethod
    def protein_to_sequence(protein_data: Union[str, torch.Tensor]) -> str:
        """Convert various protein representations to sequence string.
        
        Args:
            protein_data: Protein data (sequence string or encoded tensor)
            
        Returns:
            Protein sequence string
        """
        if isinstance(protein_data, str):
            return ProteinUtils.clean_protein_sequence(protein_data)
        
        elif isinstance(protein_data, torch.Tensor):
            # Assume one-hot encoded tensor
            if len(protein_data.shape) == 2:
                # [seq_len, num_features] -> sequence indices
                indices = torch.argmax(protein_data, dim=1)
                sequence = ''.join(ProteinUtils.IDX_TO_AA.get(idx.item(), '') 
                                 for idx in indices if idx.item() > 0)
                return sequence
        
        return ""


# Convenience functions
def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    """Convert SMILES to molecule."""
    return MolecularUtils.smiles_to_mol(smiles)

def mol_to_graph(mol: Chem.Mol) -> Optional[Data]:
    """Convert molecule to graph."""
    return MolecularUtils.mol_to_graph(mol)

def validate_smiles(smiles: str) -> bool:
    """Validate SMILES string."""
    return MolecularUtils.validate_smiles(smiles)

def validate_protein_sequence(sequence: str) -> bool:
    """Validate protein sequence."""
    return ProteinUtils.validate_protein_sequence(sequence)

def calculate_molecular_descriptors(mol: Union[Chem.Mol, str]) -> Dict[str, float]:
    """Calculate molecular descriptors."""
    return MolecularUtils.calculate_molecular_descriptors(mol)

def protein_to_sequence(protein_data: Union[str, torch.Tensor]) -> str:
    """Convert protein data to sequence."""
    return ProteinUtils.protein_to_sequence(protein_data)
