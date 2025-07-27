#!/usr/bin/env python3
"""Simple test for preprocessing functionality"""

import sys
import os
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

try:
    from data.preprocessor import DTAPreprocessor
    
    print("✓ Successfully imported DTAPreprocessor")
    
    # Test with our sample data
    config = {
        'max_protein_length': 1000,
        'max_smiles_length': 100,
        'min_affinity': 0.0,
        'max_affinity': 15.0,
        'normalize_affinity': True,
        'remove_duplicates': True,
        'validate_molecules': True,
        'validate_proteins': True,
        'max_samples': 1000,
        'random_seed': 42
    }
    
    preprocessor = DTAPreprocessor(config)
    print("✓ Successfully created DTAPreprocessor instance")
    
    # Test with our sample TSV file
    tsv_path = "./data/raw/test_sample.tsv"
    output_path = "./data/processed/test_processed.csv"
    
    if os.path.exists(tsv_path):
        print(f"✓ Found test data at {tsv_path}")
        
        # Run preprocessing
        result_path = preprocessor.process_pipeline([tsv_path], output_path)
        print(f"✓ Preprocessing completed successfully!")
        print(f"✓ Output saved to: {result_path}")
        
        # Check the results
        import pandas as pd
        df = pd.read_csv(result_path)
        print(f"✓ Processed {len(df)} samples")
        print("✓ Columns:", df.columns.tolist())
        print("✓ Sample data:")
        print(df.head())
        
    else:
        print(f"✗ Test data not found at {tsv_path}")
        
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()