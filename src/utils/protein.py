"""
Protein Processing Utilities for Enhanced DTA Project
Advanced protein sequence analysis and feature extraction.
"""

import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Optional, Tuple, Union
import logging
import re
from dataclasses import dataclass
from collections import Counter
import biotite.sequence as seq
import biotite.sequence.align as align
import biotite.structure.io.pdb as pdb


@dataclass 
class ProteinProperties:
    """Data class for protein properties."""
    length: int
    molecular_weight: float
    isoelectric_point: float
    hydrophobicity: float
    charge: float
    secondary_structure_content: Dict[str, float]
    amino_acid_composition: Dict[str, float]
    domain_count: int
    transmembrane_regions: int
    signal_peptide: bool


class ProteinProcessor:
    """Advanced protein sequence processing and analysis."""
    
    # Amino acid properties
    AA_PROPERTIES = {
        'A': {'mw': 89.09, 'pI': 6.0, 'hydro': 1.8, 'charge': 0, 'polar': False},
        'R': {'mw': 174.20, 'pI': 10.76, 'hydro': -4.5, 'charge': 1, 'polar': True},
        'N': {'mw': 132.12, 'pI': 5.41, 'hydro': -3.5, 'charge': 0, 'polar': True},
        'D': {'mw': 133.10, 'pI': 2.77, 'hydro': -3.5, 'charge': -1, 'polar': True},
        'C': {'mw': 121.15, 'pI': 5.07, 'hydro': 2.5, 'charge': 0, 'polar': False},
        'Q': {'mw': 146.15, 'pI': 5.65, 'hydro': -3.5, 'charge': 0, 'polar': True},
        'E': {'mw': 147.13, 'pI': 4.25, 'hydro': -3.5, 'charge': -1, 'polar': True},
        'G': {'mw': 75.07, 'pI': 5.97, 'hydro': -0.4, 'charge': 0, 'polar': False},
        'H': {'mw': 155.16, 'pI': 7.59, 'hydro': -3.2, 'charge': 0.1, 'polar': True},
        'I': {'mw': 131.17, 'pI': 6.02, 'hydro': 4.5, 'charge': 0, 'polar': False},
        'L': {'mw': 131.17, 'pI': 5.98, 'hydro': 3.8, 'charge': 0, 'polar': False},
        'K': {'mw': 146.19, 'pI': 9.74, 'hydro': -3.9, 'charge': 1, 'polar': True},
        'M': {'mw': 149.21, 'pI': 5.74, 'hydro': 1.9, 'charge': 0, 'polar': False},
        'F': {'mw': 165.19, 'pI': 5.48, 'hydro': 2.8, 'charge': 0, 'polar': False},
        'P': {'mw': 115.13, 'pI': 6.30, 'hydro': -1.6, 'charge': 0, 'polar': False},
        'S': {'mw': 105.09, 'pI': 5.68, 'hydro': -0.8, 'charge': 0, 'polar': True},
        'T': {'mw': 119.12, 'pI': 5.60, 'hydro': -0.7, 'charge': 0, 'polar': True},
        'W': {'mw': 204.23, 'pI': 5.89, 'hydro': -0.9, 'charge': 0, 'polar': False},
        'Y': {'mw': 181.19, 'pI': 5.66, 'hydro': -1.3, 'charge': 0, 'polar': True},
        'V': {'mw': 117.15, 'pI': 5.96, 'hydro': 4.2, 'charge': 0, 'polar': False}
    }
    
    # Standard genetic code
    GENETIC_CODE = {
        'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L',
        'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S',
        'TAT': 'Y', 'TAC': 'Y', 'TAA': '*', 'TAG': '*',
        'TGT': 'C', 'TGC': 'C', 'TGA': '*', 'TGG': 'W',
        'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',
        'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
        'CAT': 'H', 'CAC': 'H', 'CAA': 'Q', 'CAG': 'Q',
        'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R',
        'ATT': 'I', 'ATC': 'I', 'ATA': 'I', 'ATG': 'M',
        'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',
        'AAT': 'N', 'AAC': 'N', 'AAA': 'K', 'AAG': 'K',
        'AGT': 'S', 'AGC': 'S', 'AGA': 'R', 'AGG': 'R',
        'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',
        'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',
        'GAT': 'D', 'GAC': 'D', 'GAA': 'E', 'GAG': 'E',
        'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G'
    }
    
    def __init__(self, config: Dict = None):
        """Initialize protein processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Encoding parameters
        self.max_length = self.config.get('max_protein_length', 1000)
        self.encoding_dim = self.config.get('protein_encoding_dim', 26)
        
        # Analysis parameters
        self.window_size = self.config.get('window_size', 21)
        self.stride = self.config.get('stride', 1)
    
    def validate_sequence(self, sequence: str) -> bool:
        """Validate protein sequence.
        
        Args:
            sequence: Protein sequence string
            
        Returns:
            True if sequence is valid
        """
        if not sequence:
            return False
        
        # Remove whitespace and convert to uppercase
        sequence = sequence.strip().upper()
        
        # Check for valid amino acid characters
        valid_chars = set(self.AA_PROPERTIES.keys()) | {'X', 'U', 'B', 'Z', 'O'}
        return all(char in valid_chars for char in sequence)
    
    def clean_sequence(self, sequence: str) -> str:
        """Clean protein sequence.
        
        Args:
            sequence: Input protein sequence
            
        Returns:
            Cleaned protein sequence
        """
        # Remove whitespace and convert to uppercase
        sequence = sequence.strip().upper()
        
        # Remove invalid characters
        valid_chars = set(self.AA_PROPERTIES.keys()) | {'X', 'U', 'B', 'Z', 'O'}
        cleaned = ''.join(char for char in sequence if char in valid_chars)
        
        # Replace ambiguous amino acids
        replacements = {'B': 'N', 'Z': 'Q', 'U': 'C', 'O': 'K'}
        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)
        
        return cleaned
    
    def encode_sequence(self, sequence: str, method: str = 'onehot') -> torch.Tensor:
        """Encode protein sequence to numerical representation.
        
        Args:
            sequence: Protein sequence string
            method: Encoding method ('onehot', 'index', 'physicochemical')
            
        Returns:
            Encoded sequence tensor
        """
        sequence = self.clean_sequence(sequence)
        
        if method == 'onehot':
            return self._encode_onehot(sequence)
        elif method == 'index':
            return self._encode_index(sequence)
        elif method == 'physicochemical':
            return self._encode_physicochemical(sequence)
        else:
            raise ValueError(f"Unknown encoding method: {method}")
    
    def _encode_onehot(self, sequence: str) -> torch.Tensor:
        """One-hot encode protein sequence.
        
        Args:
            sequence: Protein sequence
            
        Returns:
            One-hot encoded tensor [seq_len, 20]
        """
        # Amino acid to index mapping
        aa_to_idx = {aa: i for i, aa in enumerate(sorted(self.AA_PROPERTIES.keys()))}
        aa_to_idx['X'] = len(aa_to_idx)  # Unknown amino acid
        
        # Truncate or pad sequence
        if len(sequence) > self.max_length:
            sequence = sequence[:self.max_length]
        
        # Create one-hot encoding
        encoding = torch.zeros(self.max_length, len(aa_to_idx))
        
        for i, aa in enumerate(sequence):
            if i >= self.max_length:
                break
            idx = aa_to_idx.get(aa, aa_to_idx['X'])
            encoding[i, idx] = 1.0
        
        return encoding
    
    def _encode_index(self, sequence: str) -> torch.Tensor:
        """Index encode protein sequence.
        
        Args:
            sequence: Protein sequence
            
        Returns:
            Index encoded tensor [seq_len]
        """
        aa_to_idx = {aa: i+1 for i, aa in enumerate(sorted(self.AA_PROPERTIES.keys()))}
        aa_to_idx['X'] = len(aa_to_idx)
        
        # Truncate or pad sequence
        if len(sequence) > self.max_length:
            sequence = sequence[:self.max_length]
        
        # Create index encoding
        indices = []
        for aa in sequence:
            indices.append(aa_to_idx.get(aa, aa_to_idx['X']))
        
        # Pad with zeros
        while len(indices) < self.max_length:
            indices.append(0)
        
        return torch.tensor(indices, dtype=torch.long)
    
    def _encode_physicochemical(self, sequence: str) -> torch.Tensor:
        """Encode using physicochemical properties.
        
        Args:
            sequence: Protein sequence
            
        Returns:
            Physicochemical encoded tensor [seq_len, 5]
        """
        if len(sequence) > self.max_length:
            sequence = sequence[:self.max_length]
        
        # Create physicochemical encoding
        encoding = torch.zeros(self.max_length, 5)
        
        for i, aa in enumerate(sequence):
            if i >= self.max_length:
                break
            
            if aa in self.AA_PROPERTIES:
                props = self.AA_PROPERTIES[aa]
                encoding[i] = torch.tensor([
                    props['mw'] / 200.0,      # Normalized molecular weight
                    props['pI'] / 12.0,       # Normalized pI
                    props['hydro'] / 5.0,     # Normalized hydrophobicity
                    props['charge'],          # Charge
                    float(props['polar'])     # Polarity
                ])
        
        return encoding
    
    def calculate_properties(self, sequence: str) -> ProteinProperties:
        """Calculate comprehensive protein properties.
        
        Args:
            sequence: Protein sequence
            
        Returns:
            ProteinProperties object
        """
        sequence = self.clean_sequence(sequence)
        
        if not sequence:
            return self._get_default_properties()
        
        try:
            # Basic properties
            length = len(sequence)
            molecular_weight = sum(self.AA_PROPERTIES.get(aa, {'mw': 0})['mw'] for aa in sequence)
            
            # Amino acid composition
            aa_counts = Counter(sequence)
            aa_composition = {aa: count / length for aa, count in aa_counts.items()}
            
            # Calculate isoelectric point (simplified)
            isoelectric_point = self._calculate_isoelectric_point(sequence)
            
            # Calculate hydrophobicity
            hydrophobicity = sum(self.AA_PROPERTIES.get(aa, {'hydro': 0})['hydro'] for aa in sequence) / length
            
            # Calculate net charge at pH 7
            charge = sum(self.AA_PROPERTIES.get(aa, {'charge': 0})['charge'] for aa in sequence)
            
            # Secondary structure prediction (simplified)
            secondary_structure = self._predict_secondary_structure(sequence)
            
            # Domain and feature prediction (simplified)
            domain_count = self._predict_domains(sequence)
            transmembrane_regions = self._predict_transmembrane(sequence)
            signal_peptide = self._predict_signal_peptide(sequence)
            
            return ProteinProperties(
                length=length,
                molecular_weight=molecular_weight,
                isoelectric_point=isoelectric_point,
                hydrophobicity=hydrophobicity,
                charge=charge,
                secondary_structure_content=secondary_structure,
                amino_acid_composition=aa_composition,
                domain_count=domain_count,
                transmembrane_regions=transmembrane_regions,
                signal_peptide=signal_peptide
            )
            
        except Exception as e:
            self.logger.warning(f"Failed to calculate protein properties: {e}")
            return self._get_default_properties()
    
    def _calculate_isoelectric_point(self, sequence: str) -> float:
        """Calculate isoelectric point (simplified method).
        
        Args:
            sequence: Protein sequence
            
        Returns:
            Estimated isoelectric point
        """
        # Count charged residues
        basic_count = sum(1 for aa in sequence if aa in 'KRH')
        acidic_count = sum(1 for aa in sequence if aa in 'DE')
        
        if basic_count + acidic_count == 0:
            return 7.0
        
        # Simplified calculation
        return 7.0 + (basic_count - acidic_count) / len(sequence) * 5.0
    
    def _predict_secondary_structure(self, sequence: str) -> Dict[str, float]:
        """Predict secondary structure content (simplified).
        
        Args:
            sequence: Protein sequence
            
        Returns:
            Dictionary with secondary structure fractions
        """
        # Simplified secondary structure propensities
        helix_prone = 'ADEFHIKLMQRW'
        sheet_prone = 'CFHILMTVWY'
        coil_prone = 'AGKNPQRST'
        
        helix_count = sum(1 for aa in sequence if aa in helix_prone)
        sheet_count = sum(1 for aa in sequence if aa in sheet_prone)
        coil_count = sum(1 for aa in sequence if aa in coil_prone)
        
        total = len(sequence)
        if total == 0:
            return {'helix': 0.0, 'sheet': 0.0, 'coil': 0.0}
        
        return {
            'helix': helix_count / total,
            'sheet': sheet_count / total,
            'coil': coil_count / total
        }
    
    def _predict_domains(self, sequence: str) -> int:
        """Predict number of domains (very simplified).
        
        Args:
            sequence: Protein sequence
            
        Returns:
            Estimated number of domains
        """
        # Very rough estimation based on length
        if len(sequence) < 100:
            return 1
        elif len(sequence) < 300:
            return 1 + (len(sequence) - 100) // 150
        else:
            return 2 + (len(sequence) - 300) // 200
    
    def _predict_transmembrane(self, sequence: str) -> int:
        """Predict transmembrane regions (simplified).
        
        Args:
            sequence: Protein sequence
            
        Returns:
            Number of predicted transmembrane regions
        """
        # Look for hydrophobic stretches
        tm_count = 0
        hydrophobic = 'AILVFPWM'
        
        for i in range(len(sequence) - 19):
            window = sequence[i:i+20]
            hydrophobic_count = sum(1 for aa in window if aa in hydrophobic)
            if hydrophobic_count >= 15:  # >75% hydrophobic
                tm_count += 1
                i += 19  # Skip overlapping windows
        
        return tm_count
    
    def _predict_signal_peptide(self, sequence: str) -> bool:
        """Predict signal peptide presence (simplified).
        
        Args:
            sequence: Protein sequence
            
        Returns:
            True if signal peptide is predicted
        """
        if len(sequence) < 20:
            return False
        
        # Check N-terminal characteristics
        n_terminal = sequence[:20]
        
        # Signal peptides often start with hydrophobic residues
        hydrophobic_start = sum(1 for aa in n_terminal[:10] if aa in 'AILVFPWM')
        
        # And have basic residues at the beginning
        basic_start = sum(1 for aa in n_terminal[:5] if aa in 'KR')
        
        return hydrophobic_start >= 6 and basic_start >= 1
    
    def _get_default_properties(self) -> ProteinProperties:
        """Get default protein properties for invalid sequences.
        
        Returns:
            Default ProteinProperties object
        """
        return ProteinProperties(
            length=0,
            molecular_weight=0.0,
            isoelectric_point=7.0,
            hydrophobicity=0.0,
            charge=0.0,
            secondary_structure_content={'helix': 0.0, 'sheet': 0.0, 'coil': 0.0},
            amino_acid_composition={},
            domain_count=0,
            transmembrane_regions=0,
            signal_peptide=False
        )
    
    def align_sequences(self, seq1: str, seq2: str, method: str = 'global') -> Tuple[str, str, float]:
        """Align two protein sequences.
        
        Args:
            seq1: First sequence
            seq2: Second sequence
            method: Alignment method ('global', 'local')
            
        Returns:
            Tuple of (aligned_seq1, aligned_seq2, score)
        """
        seq1 = self.clean_sequence(seq1)
        seq2 = self.clean_sequence(seq2)
        
        try:
            # Create sequence objects
            sequence1 = seq.ProteinSequence(seq1)
            sequence2 = seq.ProteinSequence(seq2)
            
            # Perform alignment
            if method == 'global':
                alignment = align.align_optimal(sequence1, sequence2, align.SubstitutionMatrix.std_protein_matrix())
            else:  # local
                alignment = align.align_optimal(sequence1, sequence2, align.SubstitutionMatrix.std_protein_matrix(), local=True)
            
            # Extract aligned sequences
            aligned_seq1 = str(alignment[0])
            aligned_seq2 = str(alignment[1])
            score = alignment.score
            
            return aligned_seq1, aligned_seq2, float(score)
            
        except Exception as e:
            self.logger.warning(f"Alignment failed: {e}")
            return seq1, seq2, 0.0
    
    def calculate_sequence_similarity(self, seq1: str, seq2: str) -> float:
        """Calculate sequence similarity.
        
        Args:
            seq1: First sequence
            seq2: Second sequence
            
        Returns:
            Similarity score (0-1)
        """
        aligned_seq1, aligned_seq2, _ = self.align_sequences(seq1, seq2)
        
        if len(aligned_seq1) != len(aligned_seq2):
            return 0.0
        
        matches = sum(1 for a, b in zip(aligned_seq1, aligned_seq2) if a == b and a != '-')
        total_positions = len(aligned_seq1.replace('-', ''))
        
        return matches / total_positions if total_positions > 0 else 0.0
    
    def extract_sequence_motifs(self, sequence: str, motif_length: int = 5) -> List[str]:
        """Extract sequence motifs of specified length.
        
        Args:
            sequence: Protein sequence
            motif_length: Length of motifs to extract
            
        Returns:
            List of sequence motifs
        """
        sequence = self.clean_sequence(sequence)
        motifs = []
        
        for i in range(len(sequence) - motif_length + 1):
            motif = sequence[i:i + motif_length]
            motifs.append(motif)
        
        return motifs


# Convenience functions
def encode_protein_sequence(sequence: str, max_length: int = 1000, method: str = 'onehot') -> torch.Tensor:
    """Encode protein sequence."""
    processor = ProteinProcessor({'max_protein_length': max_length})
    return processor.encode_sequence(sequence, method)


def calculate_protein_properties(sequence: str) -> Dict[str, float]:
    """Calculate protein properties."""
    processor = ProteinProcessor()
    properties = processor.calculate_properties(sequence)
    
    return {
        'length': properties.length,
        'molecular_weight': properties.molecular_weight,
        'isoelectric_point': properties.isoelectric_point,
        'hydrophobicity': properties.hydrophobicity,
        'charge': properties.charge,
        'helix_content': properties.secondary_structure_content.get('helix', 0.0),
        'sheet_content': properties.secondary_structure_content.get('sheet', 0.0),
        'coil_content': properties.secondary_structure_content.get('coil', 0.0),
        'domain_count': properties.domain_count,
        'transmembrane_regions': properties.transmembrane_regions,
        'signal_peptide': float(properties.signal_peptide)
    }


def validate_protein_sequence(sequence: str) -> bool:
    """Validate protein sequence."""
    processor = ProteinProcessor()
    return processor.validate_sequence(sequence)
