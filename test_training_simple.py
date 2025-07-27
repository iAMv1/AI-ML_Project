#!/usr/bin/env python3
"""Simple training test with file output"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Create log file
log_file = open("./logs/training_test.log", "w")

def log_print(message):
    print(message)
    log_file.write(message + "\n")
    log_file.flush()

try:
    log_print("Starting training component test...")
    
    # Test basic imports
    log_print("Testing imports...")
    
    try:
        import torch
        log_print(f"✓ PyTorch version: {torch.__version__}")
        log_print(f"✓ CUDA available: {torch.cuda.is_available()}")
    except Exception as e:
        log_print(f"✗ PyTorch import failed: {e}")
    
    try:
        from transformers import AutoModel
        log_print("✓ Transformers imported")
    except Exception as e:
        log_print(f"✗ Transformers import failed: {e}")
    
    try:
        from peft import LoraConfig
        log_print("✓ PEFT imported")
    except Exception as e:
        log_print(f"✗ PEFT import failed: {e}")
    
    # Test data loading
    log_print("\nTesting data loading...")
    data_path = "./data/processed/bindingdb_processed.csv"
    if os.path.exists(data_path):
        import pandas as pd
        df = pd.read_csv(data_path)
        log_print(f"✓ Data loaded: {len(df)} samples")
        log_print(f"✓ Columns: {df.columns.tolist()}")
    else:
        log_print(f"✗ Data file not found: {data_path}")
    
    log_print("\nTest completed successfully!")
    
except Exception as e:
    log_print(f"✗ Test failed: {e}")
    import traceback
    log_print(traceback.format_exc())

finally:
    log_file.close()

print("Test completed. Check ./logs/training_test.log for details.")