#!/usr/bin/env python3
"""Run the full preprocessing pipeline"""

import sys
import os
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('./logs/preprocessing_test.log')
    ]
)

def main():
    try:
        from data.preprocessor import DTAPreprocessor
        
        print("Starting preprocessing pipeline...")
        
        # Configuration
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
        
        # Create preprocessor
        preprocessor = DTAPreprocessor(config)
        
        # Input and output paths
        tsv_paths = ["./data/raw/test_sample.tsv"]
        output_path = "./data/processed/bindingdb_processed.csv"
        
        # Ensure directories exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        os.makedirs("./logs", exist_ok=True)
        
        # Run preprocessing
        result_path = preprocessor.process_pipeline(tsv_paths, output_path)
        
        print(f"Preprocessing completed successfully!")
        print(f"Output saved to: {result_path}")
        
        # Load and display results
        import pandas as pd
        df = pd.read_csv(result_path)
        print(f"Final dataset: {len(df)} samples")
        print("Columns:", df.columns.tolist())
        print("\nSample data:")
        print(df.head())
        
        return True
        
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✓ Preprocessing test completed successfully!")
    else:
        print("\n✗ Preprocessing test failed!")