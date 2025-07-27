# Test data processing
"""
Test suite for data preprocessing functions.
"""

import pytest
import os
from src.data.utils import smiles_to_mol, validate_smiles, validate_protein_sequence, protein_to_sequence

def test_smiles_to_mol_returns_none_on_invalid():
    assert smiles_to_mol("NOT_A_SMILES") is None

def test_validate_smiles_true_for_valid():
    assert validate_smiles("CCO")  # ethanol

def test_validate_smiles_false_for_invalid():
    assert not validate_smiles("INVALID_SMILES")

def test_validate_protein_sequence_true():
    assert validate_protein_sequence("MKTFFVLLL")

def test_validate_protein_sequence_false():
    assert not validate_protein_sequence("PPPEE333!!!!")

def test_protein_to_sequence_with_string():
    seq = "ACDE"
    assert protein_to_sequence(seq) == "ACDE"
