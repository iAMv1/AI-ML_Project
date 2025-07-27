#!/usr/bin/env python3
"""Test script to verify project functionality"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test core imports"""
    print("🧪 Testing core imports...")
    
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
    except ImportError as e:
        print(f"❌ PyTorch: {e}")
        
    try:
        import transformers
        print(f"✅ Transformers {transformers.__version__}")
    except ImportError as e:
        print(f"❌ Transformers: {e}")
        
    try:
        from rdkit import Chem
        print("✅ RDKit")
    except ImportError as e:
        print(f"❌ RDKit: {e}")
        
    try:
        import biotite
        print(f"✅ Biotite {biotite.__version__}")
    except ImportError as e:
        print(f"❌ Biotite: {e}")
        
    try:
        import peft
        print(f"✅ PEFT {peft.__version__}")
    except ImportError as e:
        print(f"❌ PEFT: {e}")

def test_project_modules():
    """Test project modules"""
    print("\n🧪 Testing project modules...")
    
    try:
        from utils.molecular import MolecularProcessor
        processor = MolecularProcessor()
        print("✅ MolecularProcessor")
    except ImportError as e:
        print(f"❌ MolecularProcessor: {e}")
        
    try:
        from utils.protein import ProteinProcessor
        processor = ProteinProcessor()
        print("✅ ProteinProcessor")
    except ImportError as e:
        print(f"❌ ProteinProcessor: {e}")
        
    try:
        from models.base_model import BaseModel
        print("✅ BaseModel")
    except ImportError as e:
        print(f"❌ BaseModel: {e}")

def test_molecular_processing():
    """Test molecular processing functionality"""
    print("\n🧪 Testing molecular processing...")
    
    try:
        from utils.molecular import MolecularProcessor
        processor = MolecularProcessor()
        
        # Test SMILES processing
        test_smiles = "CCO"  # Ethanol
        features = processor.get_features(test_smiles)
        fingerprint = processor.get_fingerprint(test_smiles)
        
        if features is not None and fingerprint is not None:
            print(f"✅ Molecular processing: Features shape {features.shape}, Fingerprint shape {fingerprint.shape}")
        else:
            print("❌ Molecular processing: Failed to process SMILES")
            
    except Exception as e:
        print(f"❌ Molecular processing: {e}")

def test_protein_processing():
    """Test protein processing functionality"""
    print("\n🧪 Testing protein processing...")
    
    try:
        from utils.protein import ProteinProcessor
        processor = ProteinProcessor()
        
        # Test protein sequence processing
        test_sequence = "MKWVTFISLLLLFSSAYS"
        features = processor.get_features(test_sequence)
        
        if features is not None:
            print(f"✅ Protein processing: Features shape {features.shape}")
        else:
            print("❌ Protein processing: Failed to process sequence")
            
    except Exception as e:
        print(f"❌ Protein processing: {e}")

def test_model_creation():
    """Test model creation"""
    print("\n🧪 Testing model creation...")
    
    try:
        from models.esm2_lora import ESM2LoRAModel
        
        config = {
            'model_name': 'facebook/esm2_t6_8M_UR50D',  # Small model for testing
            'hidden_dim': 320,
            'lora_r': 16,
            'lora_alpha': 32,
            'lora_dropout': 0.1,
            'output_dim': 1
        }
        
        model = ESM2LoRAModel(config)
        total_params, trainable_params = model.count_parameters()
        print(f"✅ ESM2 LoRA Model: {trainable_params:,} trainable / {total_params:,} total params")
        
    except Exception as e:
        print(f"❌ Model creation: {e}")

if __name__ == "__main__":
    print("🚀 Enhanced DTA Project Test Suite")
    print("=" * 50)
    
    test_imports()
    test_project_modules()
    test_molecular_processing()
    test_protein_processing()
    test_model_creation()
    
    print("\n" + "=" * 50)
    print("✅ Test suite completed!")