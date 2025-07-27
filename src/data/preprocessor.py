"""
Data Preprocessing Pipeline for Enhanced DTA Project
Optimized for 8GB VRAM with memory-efficient processing.
"""

import os
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from rdkit import Chem
from rdkit.Chem import Descriptors
import torch
from torch_geometric.data import Data
import pickle
from tqdm import tqdm

class DTAPreprocessor:
    """Memory-efficient preprocessor for drug-target affinity data."""
    
    def __init__(self, config: Dict):
        """Initialize preprocessor with configuration.
        
        Args:
            config: Configuration dictionary with filtering and processing parameters
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Filtering parameters
        self.max_protein_length = config.get('max_protein_length', 1000)
        self.max_smiles_length = config.get('max_smiles_length', 100)
        self.min_affinity = config.get('min_affinity', 0.0)
        self.max_affinity = config.get('max_affinity', 15.0)
        
        # Processing parameters
        self.normalize_affinity = config.get('normalize_affinity', True)
        self.remove_duplicates = config.get('remove_duplicates', True)
        
    def load_and_combine_subsets(self, tsv_paths: list) -> pd.DataFrame:
        """Load and combine data from a list of TSV files in chunks."""
        self.logger.info(f"Loading data from {len(tsv_paths)} files...")
        all_chunks = []

        for path in tsv_paths:
            self.logger.info(f"Processing {path} in chunks...")
            try:
                # Read the large file in smaller pieces (chunks)
                for chunk in pd.read_csv(path, sep='\t', chunksize=5000, low_memory=False):
                    all_chunks.append(chunk)
            except Exception as e:
                self.logger.error(f"Failed to read {path}: {e}")
                continue

        if not all_chunks:
            raise ValueError("No data could be loaded from the provided TSV files.")

        self.logger.info("Combining all loaded chunks into a single DataFrame...")
        df = pd.concat(all_chunks, ignore_index=True)
        self.logger.info(f"Successfully loaded a total of {len(df)} records.")
        return df

    def filter_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply filtering criteria to the dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Filtered DataFrame
        """
        self.logger.info("Applying filtering criteria...")
        initial_count = len(df)
        
        # Required columns check
        required_cols = ['Ligand SMILES', 'Target Sequence', 'Kd (nM)', 'Ki (nM)', 'IC50 (nM)']
        available_cols = [col for col in required_cols if col in df.columns]
        
        if not available_cols:
            raise ValueError(f"No affinity columns found. Available: {df.columns.tolist()}")
        
        # Filter by SMILES length
        if 'Ligand SMILES' in df.columns:
            df = df[df['Ligand SMILES'].str.len() <= self.max_smiles_length]
            self.logger.info(f"After SMILES length filter: {len(df)} entries")
        
        # Filter by protein sequence length
        if 'Target Sequence' in df.columns:
            df = df[df['Target Sequence'].str.len() <= self.max_protein_length]
            self.logger.info(f"After protein length filter: {len(df)} entries")
        
        # Filter by affinity values
        affinity_col = self._select_affinity_column(df)
        if affinity_col:
            # Convert to numeric and filter
            df[affinity_col] = pd.to_numeric(df[affinity_col], errors='coerce')
            df = df.dropna(subset=[affinity_col])
            
            # Apply reasonable nM range filter (1 nM to 10 mM)
            # We'll convert to pKd later in standardize_columns
            df = df[(df[affinity_col] >= 1) & (df[affinity_col] <= 10_000_000)]
            self.logger.info(f"After affinity filter: {len(df)} entries")
        
        # Remove entries with missing critical data
        critical_cols = ['Ligand SMILES', 'Target Sequence', affinity_col]
        df = df.dropna(subset=critical_cols)
        
        self.logger.info(f"Filtering complete: {initial_count} -> {len(df)} entries "
                        f"({len(df)/initial_count*100:.1f}% retained)")
        
        return df
    
    def _select_affinity_column(self, df: pd.DataFrame) -> Optional[str]:
        """Select the best available affinity column."""
        priority_cols = ['Kd (nM)', 'Ki (nM)', 'IC50 (nM)', 'EC50 (nM)']
        
        for col in priority_cols:
            if col in df.columns and not df[col].isna().all():
                self.logger.info(f"Selected affinity column: {col}")
                return col
        
        return None
    
    def standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names and create target column.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with standardized columns
        """
        self.logger.info("Standardizing columns...")
        
        # Rename columns to standard names
        column_mapping = {
            'Ligand SMILES': 'SMILES',
            'Target Sequence': 'Target_Sequence',
        }
        
        df = df.rename(columns=column_mapping)
        
        # Create target affinity column
        affinity_col = self._select_affinity_column(df)
        if affinity_col:
            df['Affinity'] = df[affinity_col]
            
            # Convert to log scale if specified
            if self.normalize_affinity:
                # Convert nM to pKd scale: pKd = -log10(Kd_nM * 1e-9)
                df['Affinity'] = -np.log10(df['Affinity'] * 1e-9)
                self.logger.info("Converted affinity to pKd scale")
        
        # Keep only essential columns
        essential_cols = ['SMILES', 'Target_Sequence', 'Affinity']
        df = df[essential_cols]
        
        return df
    
    def remove_duplicates_memory_efficient(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicates in a memory-efficient way.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with duplicates removed
        """
        if not self.remove_duplicates:
            return df
        
        self.logger.info("Removing duplicates...")
        initial_count = len(df)
        
        # Remove exact duplicates
        df = df.drop_duplicates(subset=['SMILES', 'Target_Sequence'])
        
        self.logger.info(f"Removed {initial_count - len(df)} duplicates")
        return df
    
    def validate_molecules(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate SMILES strings and remove invalid ones.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with valid molecules only
        """
        self.logger.info("Validating SMILES strings...")
        initial_count = len(df)
        
        def is_valid_smiles(smiles):
            try:
                mol = Chem.MolFromSmiles(smiles)
                return mol is not None
            except:
                return False
        
        # Check validity in batches to manage memory
        batch_size = 1000
        valid_indices = []
        
        for i in tqdm(range(0, len(df), batch_size), desc="Validating SMILES"):
            batch = df.iloc[i:i+batch_size]
            batch_valid = batch['SMILES'].apply(is_valid_smiles)
            valid_indices.extend(batch.index[batch_valid])
        
        df = df.loc[valid_indices]
        
        self.logger.info(f"SMILES validation: {initial_count} -> {len(df)} entries "
                        f"({len(df)/initial_count*100:.1f}% valid)")
        
        return df
    
    def sample_for_8gb_memory(self, df: pd.DataFrame, max_samples: int = 50000) -> pd.DataFrame:
        """Sample dataset to fit 8GB memory constraints.
        
        Args:
            df: Input DataFrame
            max_samples: Maximum number of samples to keep
            
        Returns:
            Sampled DataFrame
        """
        if len(df) <= max_samples:
            return df
        
        self.logger.info(f"Sampling {max_samples} entries from {len(df)} for 8GB memory constraint")
        
        # Stratified sampling based on affinity bins
        df['affinity_bin'] = pd.cut(df['Affinity'], bins=10, labels=False)
        
        # Sample proportionally from each bin
        sampled_dfs = []
        samples_per_bin = max_samples // 10
        
        for bin_id in range(10):
            bin_data = df[df['affinity_bin'] == bin_id]
            if len(bin_data) > 0:
                n_samples = min(len(bin_data), samples_per_bin)
                sampled = bin_data.sample(n=n_samples, random_state=42)
                sampled_dfs.append(sampled)
        
        result = pd.concat(sampled_dfs, ignore_index=True)
        result = result.drop('affinity_bin', axis=1)
        
        self.logger.info(f"Sampled dataset size: {len(result)}")
        return result
    
    def process_pipeline(self, tsv_paths: List[str], output_path: str) -> str:
        """Complete preprocessing pipeline.
        
        Args:
            tsv_paths: List of paths to TSV files
            output_path: Path to save processed data
            
        Returns:
            Path to processed data file
        """
        self.logger.info("Starting preprocessing pipeline...")
        
        # Step 1: Load and combine data
        df = self.load_and_combine_subsets(tsv_paths)
        
        # Step 2: Filter data
        df = self.filter_data(df)
        
        # Step 3: Standardize columns
        df = self.standardize_columns(df)
        
        # Step 4: Remove duplicates
        df = self.remove_duplicates_memory_efficient(df)
        
        # Step 5: Validate molecules
        df = self.validate_molecules(df)
        
        # Step 6: Sample for 8GB memory
        df = self.sample_for_8gb_memory(df)
        
        # Step 7: Save processed data
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        
        self.logger.info(f"Preprocessing complete. Saved {len(df)} entries to {output_path}")
        
        # Print summary statistics
        self._print_summary_stats(df)
        
        return output_path
    
    def _print_summary_stats(self, df: pd.DataFrame):
        """Print summary statistics of processed data."""
        self.logger.info("\n=== PREPROCESSING SUMMARY ===")
        self.logger.info(f"Total samples: {len(df)}")
        self.logger.info(f"Unique SMILES: {df['SMILES'].nunique()}")
        self.logger.info(f"Unique targets: {df['Target_Sequence'].nunique()}")
        
        if 'Affinity' in df.columns:
            self.logger.info(f"Affinity range: {df['Affinity'].min():.2f} - {df['Affinity'].max():.2f}")
            self.logger.info(f"Affinity mean: {df['Affinity'].mean():.2f}")
            self.logger.info(f"Affinity std: {df['Affinity'].std():.2f}")
        
        # Memory usage estimation
        memory_mb = df.memory_usage(deep=True).sum() / 1024**2
        self.logger.info(f"DataFrame memory usage: {memory_mb:.1f} MB")
        self.logger.info("="*30)


if __name__ == "__main__":
    # Example usage
    config = {
        'max_protein_length': 1000,
        'max_smiles_length': 100,
        'min_affinity': 0.0,
        'max_affinity': 15.0,
        'normalize_affinity': True,
        'remove_duplicates': True
    }
    
    preprocessor = DTAPreprocessor(config)
    print(f"Found TSV paths: {tsv_paths}")
    # Process sample data
    tsv_paths = [
        "./data/raw/bindingdb_extracted.tsv",
    ]
    
    output_path = "./data/processed/bindingdb_processed.csv"
    preprocessor.process_pipeline(tsv_paths, output_path)
