"""
Molecular Processing Utilities for Enhanced DTA Project
Advanced molecular feature extraction and processing.
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem, Crippen, Lipinski
from rdkit.Chem.rdMolDescriptors import CalcNumRotatableBonds, CalcTPSA
from rdkit.Chem.Descriptors import ExactMolWt, MolLogP, NumHDonors, NumHAcceptors
import torch
from torch_geometric.data import Data
from typing import Dict, List, Optional, Tuple, Union
import logging
from dataclasses import dataclass


@dataclass
class MolecularProperties:
    """Data class for molecular properties."""
    molecular_weight: float
    logp: float
    hbd: int  # Hydrogen bond donors
    hba: int  # Hydrogen bond acceptors
    rotatable_bonds: int
    aromatic_rings: int
    tpsa: float  # Topological polar surface area
    qed: float   # Quantitative estimate of drug-likeness
    lipinski_violations: int
    heavy_atom_count: int
    formal_charge: int
    is_drug_like: bool


class MolecularProcessor:
    """Advanced molecular processing and feature extraction."""
    
    def __init__(self, config: Dict = None):
        """Initialize molecular processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Feature dimensions
        self.atom('atom_feature_dim', 78)
        self.bond_feature_dim = self.config.get('bond_feature_dim', 10)
        
        # Processing options
        self.add_hydrogens = self.config.get('add_hydrogens', False)
        self.sanitize = self.config.get('sanitize', True)
        self.remove_stereochemistry = self.config.get('remove_stereochemistry', False)
    
    def smiles_to_mol(self, smiles: str) -> Optional[Chem.Mol]:
        """Convert SMILES to RDKit molecule with error handling.
        
        Args:
            smiles: SMILES string
            
        Returns:
            RDKit molecule or None if conversion fails
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            
            if self.sanitize:
                Chem.SanitizeMol(mol)
            
            if self.remove_stereochemistry:
                Chem.RemoveStereochemistry(mol)
            
            if self.add_hydrogens:
                mol = Chem.AddHs(mol)
            
            return mol
        except Exception as e:
            self.logger.warning(f"Failed to convert SMILES '{smiles}': {e}")
            return None
    
    def mol_to_graph(self, mol: Chem.Mol) -> Optional[Data]:
        """Convert molecule to PyTorch Geometric graph.
        
        Args:
            mol: RDKit molecule
            
        Returns:
            PyTorch Geometric Data object
        """
        if mol is None:
            return None
        
        try:
            # Extract atom features
            atom_features = []
            for atom in mol.GetAtoms():
                features = self._extract_atom_features(atom)
                atom_features.append(features)
            
            # Extract bond features and connectivity
            edge_indices = []
            edge_features = []
            
            for bond in mol.GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()
                
                bond_feat = self._extract_bond_features(bond)
                
                # Add both directions for undirected graph
                edge_indices.extend([[i, j], [j, i]])
                edge_features.extend([bond_feat, bond_feat])
            
            # Convert to tensors
            x = torch.tensor(atom_features, dtype=torch.float32)
            
            if edge_indices:
                edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
                edge_attr = torch.tensor(edge_features, dtype=torch.float32)
            else:
                # Handle molecules with no bonds (single atoms)
                edge_index = torch.empty((2, 0), dtype=torch.long)
                edge_attr = torch.empty((0, self.bond_feature_dim), dtype=torch.float32)
            
            # Create graph data
            data = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                num_nodes=len(atom_features)
            )
            
            return data
            
        except Exception as e:
            self.logger.warning(f"Failed to convert molecule to graph: {e}")
            return None
    
    def _extract_atom_features(self, atom: Chem.Atom) -> List[float]:
        """Extract comprehensive atom features.
        
        Args:
            atom: RDKit atom object
            
        Returns:
            List of atom features
        """
        # Basic atomic properties
        features = [
            atom.GetAtomicNum(),                    # Atomic number
            atom.GetDegree(),                       # Degree
            atom.GetFormalCharge(),                 # Formal charge
            atom.GetHybridization().real,           # Hybridization
            int(atom.GetIsAromatic()),              # Is aromatic
            atom.GetNumRadicalElectrons(),          # Radical electrons
            atom.GetTotalNumHs(),                   # Total hydrogens
            int(atom.IsInRing()),                   # Is in ring
            atom.GetMass(),                         # Atomic mass
            int(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED),  # Is chiral
        ]
        
        # Additional features
        features.extend([
            atom.GetTotalValence(),                 # Total valence
            atom.GetNumImplicitHs(),                # Implicit hydrogens
            atom.GetExplicitValence(),              # Explicit valence
            int(atom.GetSymbol() == 'C'),           # Is carbon
            int(atom.GetSymbol() == 'N'),           # Is nitrogen
            int(atom.GetSymbol() == 'O'),           # Is oxygen
            int(atom.GetSymbol() == 'S'),           # Is sulfur
            int(atom.GetSymbol() == 'P'),           # Is phosphorus
            int(atom.GetSymbol() == 'F'),           # Is fluorine
            int(atom.GetSymbol() == 'Cl'),          # Is chlorine
            int(atom.GetSymbol() == 'Br'),          # Is bromine
            int(atom.GetSymbol() == 'I'),           # Is iodine
        ])
        
        # Ring features
        if atom.IsInRing():
            features.extend([
                int(atom.IsInRingSize(3)),          # In 3-ring
                int(atom.IsInRingSize(4)),          # In 4-ring
                int(atom.IsInRingSize(5)),          # In 5-ring
                int(atom.IsInRingSize(6)),          # In 6-ring
                int(atom.IsInRingSize(7)),          # In 7-ring
                int(atom.IsInRingSize(8)),          # In 8-ring
            ])
        else:
            features.extend([0] * 6)
        
        # Pad or truncate to desired dimension
        if len(features) < self.atom_feature_dim:
            features.extend([0.0] * (self.atom_feature_dim - len(features)))
        else:
            features = features[:self.atom_feature_dim]
        
        return features
    
    def _extract_bond_features(self, bond: Chem.Bond) -> List[float]:
        """Extract bond features.
        
        Args:
            bond: RDKit bond object
            
        Returns:
            List of bond features
        """
        features = [
            bond.GetBondTypeAsDouble(),             # Bond type
            int(bond.GetIsAromatic()),              # Is aromatic
            int(bond.IsInRing()),                   # Is in ring
            int(bond.GetStereo() != Chem.BondStereo.STEREONONE),  # Has stereo
            int(bond.GetIsConjugated()),            # Is conjugated
        ]
        
        # Bond type one-hot encoding
        bond_types = [
            Chem.rdchem.BondType.SINGLE,
            Chem.rdchem.BondType.DOUBLE,
            Chem.rdchem.BondType.TRIPLE,
            Chem.rdchem.BondType.AROMATIC
        ]
        
        for bt in bond_types:
            features.append(int(bond.GetBondType() == bt))
        
        # Ensure correct dimension
        features = features[:self.bond_feature_dim]
        if len(features) < self.bond_feature_dim:
            features.extend([0.0] * (self.bond_feature_dim - len(features)))
        
        return features
    
    def calculate_molecular_properties(self, mol: Union[Chem.Mol, str]) -> MolecularProperties:
        """Calculate comprehensive molecular properties.
        
        Args:
            mol: RDKit molecule or SMILES string
            
        Returns:
            MolecularProperties object
        """
        if isinstance(mol, str):
            mol = self.smiles_to_mol(mol)
        
        if mol is None:
            # Return default values for invalid molecules
            return MolecularProperties(
                molecular_weight=0.0, logp=0.0, hbd=0, hba=0,
                rotatable_bonds=0, aromatic_rings=0, tpsa=0.0,
                qed=0.0, lipinski_violations=5, heavy_atom_count=0,
                formal_charge=0, is_drug_like=False
            )
        
        try:
            # Basic descriptors
            mw = ExactMolWt(mol)
            logp = MolLogP(mol)
            hbd = NumHDonors(mol)
            hba = NumHAcceptors(mol)
            rotatable_bonds = CalcNumRotatableBonds(mol)
            aromatic_rings = Descriptors.NumAromaticRings(mol)
            tpsa = CalcTPSA(mol)
            qed = Descriptors.qed(mol)
            heavy_atoms = mol.GetNumHeavyAtoms()
            formal_charge = Chem.rdmolops.GetFormalCharge(mol)
            
            # Lipinski's Rule of Five violations
            lipinski_violations = 0
            if mw > 500: lipinski_violations += 1
            if logp > 5: lipinski_violations += 1
            if hbd > 5: lipinski_violations += 1
            if hba > 10: lipinski_violations += 1
            
            # Drug-likeness (Lipinski compliance + additional filters)
            is_drug_like = (
                lipinski_violations <= 1 and
                tpsa <= 140 and
                rotatable_bonds <= 10 and
                50 <= mw <= 500
            )
            
            return MolecularProperties(
                molecular_weight=mw,
                logp=logp,
                hbd=hbd,
                hba=hba,
                rotatable_bonds=rotatable_bonds,
                aromatic_rings=aromatic_rings,
                tpsa=tpsa,
                qed=qed,
                lipinski_violations=lipinski_violations,
                heavy_atom_count=heavy_atoms,
                formal_charge=formal_charge,
                is_drug_like=is_drug_like
            )
            
        except Exception as e:
            self.logger.warning(f"Failed to calculate molecular properties: {e}")
            return MolecularProperties(
                molecular_weight=0.0, logp=0.0, hbd=0, hba=0,
                rotatable_bonds=0, aromatic_rings=0, tpsa=0.0,
                qed=0.0, lipinski_violations=5, heavy_atom_count=0,
                formal_charge=0, is_drug_like=False
            )
    
    def generate_molecular_fingerprints(self, mol: Union[Chem.Mol, str], 
                                      fp_type: str = 'morgan', **kwargs) -> Optional[np.ndarray]:
        """Generate molecular fingerprints.
        
        Args:
            mol: RDKit molecule or SMILES string
            fp_type: Type of fingerprint ('morgan', 'maccs', 'topological')
            **kwargs: Additional arguments for fingerprint generation
            
        Returns:
            Fingerprint as numpy array
        """
        if isinstance(mol, str):
            mol = self.smiles_to_mol(mol)
        
        if mol is None:
            return None
        
        try:
            if fp_type.lower() == 'morgan':
                radius = kwargs.get('radius', 2)
                nbits = kwargs.get('nbits', 1024)
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
                
            elif fp_type.lower() == 'maccs':
                fp = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
                
            elif fp_type.lower() == 'topological':
                nbits = kwargs.get('nbits', 1024)
                fp = Chem.RDKFingerprint(mol, fpSize=nbits)
                
            else:
                raise ValueError(f"Unknown fingerprint type: {fp_type}")
            
            return np.array(fp)
            
        except Exception as e:
            self.logger.warning(f"Failed to generate {fp_type} fingerprint: {e}")
            return None
    
    def standardize_smiles(self, smiles: str) -> Optional[str]:
        """Standardize SMILES string.
        
        Args:
            smiles: Input SMILES string
            
        Returns:
            Standardized canonical SMILES or None if invalid
        """
        mol = self.smiles_to_mol(smiles)
        if mol is None:
            return None
        
        try:
            return Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            return None
    
    def is_valid_drug_molecule(self, mol: Union[Chem.Mol, str]) -> bool:
        """Check if molecule satisfies basic drug-likeness criteria.
        
        Args:
            mol: RDKit molecule or SMILES string
            
        Returns:
            True if molecule is drug-like
        """
        properties = self.calculate_molecular_properties(mol)
        return properties.is_drug_like
    
    def filter_problematic_groups(self, mol: Union[Chem.Mol, str]) -> bool:
        """Check for problematic chemical groups.
        
        Args:
            mol: RDKit molecule or SMILES string
            
        Returns:
            True if molecule contains problematic groups
        """
        if isinstance(mol, str):
            mol = self.smiles_to_mol(mol)
        
        if mol is None:
            return True
        
        # SMARTS patterns for problematic groups
        problematic_smarts = [
            '[#1][#16]',           # Sulfur-hydrogen (thiols)
            '[#16X2H0][#16X2H0]',  # Disulfides
            '[#7][#7]',            # Azo compounds
            '[#15](=[#8])[#8]',    # Phosphates
            '[CX4][Cl,Br,I]',      # Alkyl halides
            '[#6]=[#7][#7]=[#6]',  # Hydrazones
            '[#8][#8]',            # Peroxides
        ]
        
        for smarts in problematic_smarts:
            if mol.HasSubstructMatch(Chem.MolFromSmarts(smarts)):
                return True
        
        return False
    
    def calculate_similarity(self, mol1: Union[Chem.Mol, str], 
                           mol2: Union[Chem.Mol, str], 
                           method: str = 'tanimoto') -> float:
        """Calculate molecular similarity.
        
        Args:
            mol1: First molecule
            mol2: Second molecule
            method: Similarity method ('tanimoto', 'dice')
            
        Returns:
            Similarity score (0-1)
        """
        if isinstance(mol1, str):
            mol1 = self.smiles_to_mol(mol1)
        if isinstance(mol2, str):
            mol2 = self.smiles_to_mol(mol2)
        
        if mol1 is None or mol2 is None:
            return 0.0
        
        try:
            # Generate Morgan fingerprints
            fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2, nBits=1024)
            fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2, nBits=1024)
            
            if method.lower() == 'tanimoto':
                return Chem.DataStructs.TanimotoSimilarity(fp1, fp2)
            elif method.lower() == 'dice':
                return Chem.DataStructs.DiceSimilarity(fp1, fp2)
            else:
                raise ValueError(f"Unknown similarity method: {method}")
                
        except Exception as e:
            self.logger.warning(f"Failed to calculate similarity: {e}")
            return 0.0


# Convenience functions
def calculate_molecular_properties(smiles: str) -> Dict[str, float]:
    """Calculate molecular properties for a SMILES string.
    
    Args:
        smiles: SMILES string
        
    Returns:
        Dictionary of molecular properties
    """
    processor = MolecularProcessor()
    properties = processor.calculate_molecular_properties(smiles)
    
    return {
        'molecular_weight': properties.molecular_weight,
        'logp': properties.logp,
        'hbd': properties.hbd,
        'hba': properties.hba,
        'rotatable_bonds': properties.rotatable_bonds,
        'aromatic_rings': properties.aromatic_rings,
        'tpsa': properties.tpsa,
        'qed': properties.qed,
        'lipinski_violations': properties.lipinski_violations,
        'heavy_atom_count': properties.heavy_atom_count,
        'formal_charge': properties.formal_charge,
        'is_drug_like': properties.is_drug_like
    }


def standardize_smiles(smiles: str) -> Optional[str]:
    """Standardize SMILES string."""
    processor = MolecularProcessor()
    return processor.standardize_smiles(smiles)


def generate_molecular_fingerprints(smiles: str, fp_type: str = 'morgan', **kwargs) -> Optional[np.ndarray]:
    """Generate molecular fingerprints."""
    processor = MolecularProcessor()
    return processor.generate_molecular_fingerprints(smiles, fp_type, **kwargs)


def validate_drug_molecule(smiles: str) -> bool:
    """Check if molecule is drug-like."""
    processor = MolecularProcessor()
    return processor.is_valid_drug_molecule(smiles)
