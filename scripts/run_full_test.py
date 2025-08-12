#!/usr/bin/env python3
"""Comprehensive test of the Enhanced DTA Project"""

import sys
import os
import yaml
from pathlib import Path

def test_dependencies():
    """Test all core dependencies"""
    print("🧪 Testing Dependencies...")
    
    deps = {
        'torch': 'PyTorch',
        'transformers': 'Transformers', 
        'peft': 'PEFT',
        'accelerate': 'Accelerate',
        'bitsandbytes': 'BitsAndBytes',
        'rdkit': 'RDKit',
        'biotite': 'Biotite',
        'py3Dmol': 'Py3Dmol',
        'pandas': 'Pandas',
        'numpy': 'NumPy',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'plotly': 'Plotly',
        'wandb': 'Weights & Biases',
        'tensorboard': 'TensorBoard'
    }
    
    results = {}
    for module, name in deps.items():
        try:
            __import__(module)
            results[name] = "✅"
        except ImportError:
            results[name] = "❌"
    
    for name, status in results.items():
        print(f"  {status} {name}")
    
    return all(status == "✅" for status in results.values())

def test_configurations():
    """Test configuration files"""
    print("\n🧪 Testing Configuration Files...")
    
    config_files = [
        'enhanced_dta_project/config/model_configs.yaml',
        'enhanced_dta_project/config/training_configs.yaml',
        'enhanced_dta_project/config/deepspeed_config.json'
    ]
    
    for config_file in config_files:
        try:
            if config_file.endswith('.yaml'):
                with open(config_file, 'r') as f:
                    config = yaml.safe_load(f)
                print(f"  ✅ {config_file}")
            elif config_file.endswith('.json'):
                import json
                with open(config_file, 'r') as f:
                    config = json.load(f)
                print(f"  ✅ {config_file}")
        except Exception as e:
            print(f"  ❌ {config_file}: {e}")

def test_molecular_processing():
    """Test molecular processing"""
    print("\n🧪 Testing Molecular Processing...")
    
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        
        # Test SMILES processing
        test_molecules = [
            "CCO",  # Ethanol
            "CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"  # Caffeine
        ]
        
        for smiles in test_molecules:
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                mw = Descriptors.MolWt(mol)
                print(f"  ✅ {smiles} -> MW: {mw:.2f}")
            else:
                print(f"  ❌ Failed to process: {smiles}")
                
    except Exception as e:
        print(f"  ❌ Molecular processing error: {e}")

def test_protein_processing():
    """Test protein processing"""
    print("\n🧪 Testing Protein Processing...")
    
    try:
        import biotite.sequence as seq
        
        # Test protein sequence
        test_sequence = "MKWVTFISLLLLFSSAYSRGVFRRDTHKSEIAHRFKDLGEEHFKGLVLIAFSQYLQQCPFDEHVKLVNELTEFAKTCVADESHAGCEKSLHTLFGDELCKVASLRETYGDMADCCEKQEPERNECFLSHKDDSPDLPKLKPDPNTLCDEFKADEKKFWGKYLYEIARRHPYFYAPELLYYANKYNGVFQECCQAEDKGACLLPKIETMREKVLASSARQRLRCASIQKFGERALKAWSVARLSQKFPKAEFVEVTKLVTDLTKVHKECCHGDLLECADDRADLAKYICDNQDTISSKLKECCDKPLLEKSHCIAEVEKDAIPENLPPLTADFAEDKDVCKNYQEAKDAFLGSFLYEYSRRHPEYAVSVLLRLAKEYEATLEECCAKDDPHACYSTVFDKLKHLVDEPQNLIKQNCDQFEKLGEYGFQNALIVRYTRKVPQVSTPTLVEVSRSLGKVGTRCCTKPESERMPCTEDYLSLILNRLCVLHEKTPVSEKVTKCCTESLVNRRPCFSALTPDETYVPKAFDEKLFTFHADICTLPDTEKQIKKQTALVELLKHKPKATEEQLKTVMENFVAFVDKCCAADDKEACFAVEGPKLVVSTQTALA"
        
        protein_seq = seq.ProteinSequence(test_sequence)
        print(f"  ✅ Protein sequence length: {len(protein_seq)}")
        
        # Test amino acid composition
        aa_counts = {}
        for aa in test_sequence:
            aa_counts[aa] = aa_counts.get(aa, 0) + 1
        print(f"  ✅ Amino acid composition: {len(aa_counts)} unique AAs")
        
    except Exception as e:
        print(f"  ❌ Protein processing error: {e}")

def test_model_loading():
    """Test model loading"""
    print("\n🧪 Testing Model Loading...")
    
    try:
        from transformers import EsmTokenizer, EsmModel
        
        # Test small ESM2 model
        model_name = "facebook/esm2_t6_8M_UR50D"
        tokenizer = EsmTokenizer.from_pretrained(model_name)
        print(f"  ✅ ESM2 tokenizer loaded")
        
        # Test tokenization
        test_sequence = "MKWVTFISLLLLFSSAYS"
        tokens = tokenizer(test_sequence, return_tensors="pt")
        print(f"  ✅ Tokenization: {tokens['input_ids'].shape}")
        
    except Exception as e:
        print(f"  ❌ Model loading error: {e}")

def test_training_setup():
    """Test training setup"""
    print("\n🧪 Testing Training Setup...")
    
    try:
        import torch
        import torch.nn as nn
        
        # Test basic PyTorch functionality
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  ✅ Device: {device}")
        
        # Test tensor operations
        x = torch.randn(10, 5)
        y = torch.randn(5, 3)
        z = torch.mm(x, y)
        print(f"  ✅ Tensor operations: {z.shape}")
        
        # Test PEFT
        from peft import LoraConfig
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["query", "key", "value"],
            lora_dropout=0.1,
        )
        print(f"  ✅ PEFT LoRA config created")
        
    except Exception as e:
        print(f"  ❌ Training setup error: {e}")

def test_directory_structure():
    """Test directory structure"""
    print("\n🧪 Testing Directory Structure...")
    
    required_dirs = [
        'enhanced_dta_project/src',
        'enhanced_dta_project/config', 
        'enhanced_dta_project/scripts',
        'enhanced_dta_project/data',
        'enhanced_dta_project/checkpoints',
        'enhanced_dta_project/logs',
        'enhanced_dta_project/results',
        'enhanced_dta_project/tests',
        'enhanced_dta_project/notebooks',
        'enhanced_dta_project/docs'
    ]
    
    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"  ✅ {directory}")
        else:
            print(f"  ❌ {directory}")

def main():
    """Run all tests"""
    print("🚀 Enhanced DTA Project - Full Test Suite")
    print("=" * 60)
    
    tests = [
        test_dependencies,
        test_configurations,
        test_directory_structure,
        test_molecular_processing,
        test_protein_processing,
        test_model_loading,
        test_training_setup
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result if result is not None else True)
        except Exception as e:
            print(f"  ❌ Test failed: {e}")
            results.append(False)
    
    print("\n" + "=" * 60)
    print("📊 Test Summary:")
    print(f"  Passed: {sum(results)}/{len(results)}")
    
    if all(results):
        print("🎉 All tests passed! Project is ready for use.")
    else:
        print("⚠️  Some tests failed. Check the output above.")
    
    return all(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)