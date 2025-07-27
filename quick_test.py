#!/usr/bin/env python3
"""Quick test to run preprocessing with minimal data"""

import sys
from pathlib import Path
import os

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Create a minimal test dataset
import pandas as pd

# Create test data directory
test_data_dir = Path("./data/test")
test_data_dir.mkdir(exist_ok=True)

# Create a small test TSV file
test_data = {
    'UniProt (SwissProt) Primary ID of Target Chain': ['P12345', 'P67890', 'P11111'],
    'BindingDB Target Chain Sequence': [
        'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWUSFGVLLLWEQALVDVGDSAQGVEQNWAMNPKMFTRLGVLPLPGYKYLVLDLTKGQIFVDAAVDLGIVDQSQQAYQEAFEISKKEMQPTHPIRLGLALNFSVFYYEILNSPEKACSLAKTAFDEAIAELDTLNEESYKDSTLIMQLLRDNLTLWTSENQGDEGDAGEGEN',
        'MKTIAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWUSFGVLLLWEQALVDVGDSAQGVEQNWAMNPKMFTRLGVLPLPGYKYLVLDLTKGQIFVDAAVDLGIVDQSQQAYQEAFEISKKEMQPTHPIRLGLALNFSVFYYEILNSPEKACSLAKTAFDEAIAELDTLNEESYKDSTLIMQLLRDNLTLWTSENQGDEGDAGEGEN',
        'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWUSFGVLLLWEQALVDVGDSAQGVEQNWAMNPKMFTRLGVLPLPGYKYLVLDLTKGQIFVDAAVDLGIVDQSQQAYQEAFEISKKEMQPTHPIRLGLALNFSVFYYEILNSPEKACSLAKTAFDEAIAELDTLNEESYKDSTLIMQLLRDNLTLWTSENQGDEGDAGEGEN'
    ],
    'Ligand SMILES': [
        'CCO',
        'CC(C)O', 
        'CCCCO'
    ],
    'Ki (nM)': [100.0, 250.0, 50.0]
}

test_df = pd.DataFrame(test_data)
test_tsv_path = test_data_dir / "test_bindingdb.tsv"
test_df.to_csv(test_tsv_path, sep='\t', index=False)

print(f"Created test data at: {test_tsv_path}")
print(f"Test data shape: {test_df.shape}")
print("Test data preview:")
print(test_df.head())

# Now try to run preprocessing on this test data
try:
    from data.preprocessor import DTAPreprocessor
    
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
    output_path = test_data_dir / "processed_test.csv"
    
    print("\nRunning preprocessing...")
    result_path = preprocessor.process_pipeline([str(test_tsv_path)], str(output_path))
    
    # Load and display results
    result_df = pd.read_csv(result_path)
    print(f"\nProcessed data shape: {result_df.shape}")
    print("Processed data preview:")
    print(result_df.head())
    
    print("\n✓ Preprocessing test successful!")
    
except Exception as e:
    print(f"\n✗ Preprocessing test failed: {e}")
    import traceback
    traceback.print_exc()