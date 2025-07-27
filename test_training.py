#!/usr/bin/env python3
"""Test training components"""

import sys
import os
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def test_imports():
    """Test if all training components can be imported"""
    try:
        from models.esm2_lora import ESM2LoRAModel
        print("✓ ESM2LoRAModel imported successfully")
    except Exception as e:
        print(f"✗ Failed to import ESM2LoRAModel: {e}")
        return False
    
    try:
        from data.dataset import DTADataModule
        print("✓ DTADataModule imported successfully")
    except Exception as e:
        print(f"✗ Failed to import DTADataModule: {e}")
        return False
    
    try:
        from training.trainer import DTATrainer
        print("✓ DTATrainer imported successfully")
    except Exception as e:
        print(f"✗ Failed to import DTATrainer: {e}")
        return False
    
    return True

def test_data_loading():
    """Test if data can be loaded"""
    try:
        from data.dataset import DTADataModule
        
        data_path = "./data/processed/bindingdb_processed.csv"
        if not os.path.exists(data_path):
            print(f"✗ Data file not found: {data_path}")
            return False
        
        config = {
            'train_split': 0.8,
            'val_split': 0.1,
            'test_split': 0.1,
            'batch_size': 2,
            'num_workers': 0,  # Use 0 for testing
            'max_protein_length': 1000,
            'max_smiles_length': 100,
            'cache_dir': './data/cache'
        }
        
        data_module = DTADataModule(data_path, config)
        train_dataset, val_dataset, test_dataset = data_module.get_datasets()
        
        print(f"✓ Data loaded successfully:")
        print(f"  Training samples: {len(train_dataset)}")
        print(f"  Validation samples: {len(val_dataset)}")
        print(f"  Test samples: {len(test_dataset)}")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed to load data: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model_creation():
    """Test if model can be created"""
    try:
        from models.esm2_lora import ESM2LoRAModel
        
        config = {
            'model_name': "facebook/esm2_t6_8M_UR50D",
            'task_type': "FEATURE_EXTRACTION",
            'r': 8,
            'lora_alpha': 16,
            'target_modules': ["query", "value"],
            'lora_dropout': 0.1,
            'bias': "none",
            'hidden_dim': 320,
            'output_dim': 1
        }
        
        model = ESM2LoRAModel(config)
        print("✓ ESM2LoRAModel created successfully")
        
        # Test model parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Trainable ratio: {trainable_params/total_params*100:.2f}%")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed to create model: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("Testing training components...")
    print("="*50)
    
    # Test imports
    print("\n1. Testing imports...")
    if not test_imports():
        return False
    
    # Test data loading
    print("\n2. Testing data loading...")
    if not test_data_loading():
        return False
    
    # Test model creation
    print("\n3. Testing model creation...")
    if not test_model_creation():
        return False
    
    print("\n" + "="*50)
    print("✓ All training component tests passed!")
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)