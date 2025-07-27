import pandas as pd
import os

# Test basic pandas functionality
print("Testing basic functionality...")

# Read our test TSV
tsv_path = "./data/raw/test_sample.tsv"
if os.path.exists(tsv_path):
    df = pd.read_csv(tsv_path, sep='\t')
    print(f"Loaded {len(df)} rows from test data")
    print("Columns:", df.columns.tolist())
    
    # Basic processing
    df_clean = df.dropna()
    print(f"After dropna: {len(df_clean)} rows")
    
    # Save to processed
    output_path = "./data/processed/simple_test.csv"
    df_clean.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")
    
else:
    print(f"Test file not found: {tsv_path}")

print("Test completed!")