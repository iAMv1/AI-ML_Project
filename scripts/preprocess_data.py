#!/usr/bin/env python3
"""
Data Preprocessing Script for Enhanced DTA Project
Complete data preprocessing pipeline with advanced filtering and validation.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import yaml
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import time

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.download_bindingdb import BindingDBDownloader
from data.preprocessor import DTAPreprocessor
from data.dataset import DTADataModule
from utils.logging_utils import setup_logger, log_memory_usage
from utils.visualization import plot_molecular_structure
from training.memory_efficient import setup_memory_optimization


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess BindingDB data for Enhanced DTA training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Input/Output
    parser.add_argument('--config', type=str, default='config/training_configs.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data-dir', type=str, default='./data',
                       help='Data directory path')
    parser.add_argument('--output-dir', type=str, default='./data/processed',
                       help='Output directory for processed data')
    
    # Data source options
    parser.add_argument('--download', action='store_true', default=False,
                       help='Download fresh data from BindingDB')
    parser.add_argument('--subsets', nargs='+', 
                       choices=['curated', 'covid19', 'pubchem'],
                       default=['curated', 'covid19', 'pubchem'],
                       help='BindingDB subsets to download')
    
    # Preprocessing options
    parser.add_argument('--max-protein-length', type=int, default=1000,
                       help='Maximum protein sequence length')
    parser.add_argument('--max-smiles-length', type=int, default=100,
                       help='Maximum SMILES string length')
    parser.add_argument('--min-affinity', type=float, default=0.0,
                       help='Minimum affinity value (pKd scale)')
    parser.add_argument('--max-affinity', type=float, default=15.0,
                       help='Maximum affinity value (pKd scale)')
    parser.add_argument('--max-samples', type=int, default=50000,
                       help='Maximum number of samples to keep (for 8GB VRAM)')
    
    # Quality control
    parser.add_argument('--remove-duplicates', action='store_true', default=True,
                       help='Remove duplicate drug-target pairs')
    parser.add_argument('--validate-molecules', action='store_true', default=True,
                       help='Validate SMILES strings using RDKit')
    parser.add_argument('--validate-proteins', action='store_true', default=True,
                       help='Validate protein sequences')
    
    # Analysis and visualization
    parser.add_argument('--create-analysis', action='store_true', default=True,
                       help='Create data analysis plots')
    parser.add_argument('--sample-molecules', type=int, default=10,
                       help='Number of sample molecules to visualize')
    
    # Splits
    parser.add_argument('--train-split', type=float, default=0.8,
                       help='Training split ratio')
    parser.add_argument('--val-split', type=float, default=0.1,
                       help='Validation split ratio')
    parser.add_argument('--test-split', type=float, default=0.1,
                       help='Test split ratio')
    
    # System
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO', help='Logging level')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--n-jobs', type=int, default=4,
                       help='Number of parallel jobs')
    
    return parser.parse_args()


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def setup_directories(args):
    """Setup necessary directories."""
    directories = [
        args.data_dir,
        os.path.join(args.data_dir, 'raw'),
        args.output_dir,
        os.path.join(args.data_dir, 'splits'),
        os.path.join(args.data_dir, 'cache'),
        './logs',
        './results/preprocessing'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def download_data(args, logger) -> List[str]:
    """Download BindingDB data."""
    logger.info("Downloading BindingDB data...")
    
    downloader = BindingDBDownloader(os.path.join(args.data_dir, 'raw'))
    
    # Show available subsets
    subset_info = downloader.get_subset_info()
    logger.info("Available BindingDB subsets:")
    for name, info in subset_info.items():
        logger.info(f"  {name}: {info['description']} ({info['size_mb']} MB)")
    
    # Download requested subsets
    tsv_paths = []
    total_size_mb = 0
    
    for subset in args.subsets:
        try:
            path = downloader.download_subset(subset)
            tsv_paths.append(path)
            
            # Get file size
            size_mb = os.path.getsize(path) / (1024 * 1024)
            total_size_mb += size_mb
            logger.info(f"Downloaded {subset}: {path} ({size_mb:.1f} MB)")
            
        except Exception as e:
            logger.error(f"Failed to download {subset}: {e}")
    
    logger.info(f"Total downloaded: {total_size_mb:.1f} MB")
    return tsv_paths


def create_preprocessing_config(args) -> Dict:
    """Create preprocessing configuration from arguments."""
    return {
        'max_protein_length': args.max_protein_length,
        'max_smiles_length': args.max_smiles_length,
        'min_affinity': args.min_affinity,
        'max_affinity': args.max_affinity,
        'normalize_affinity': True,
        'remove_duplicates': args.remove_duplicates,
        'validate_molecules': args.validate_molecules,
        'validate_proteins': args.validate_proteins,
        'max_samples': args.max_samples,
        'random_seed': args.seed
    }


def analyze_data(df: pd.DataFrame, output_dir: str, logger):
    """Create comprehensive data analysis."""
    logger.info("Creating data analysis...")
    
    analysis_dir = Path(output_dir) / 'analysis'
    analysis_dir.mkdir(exist_ok=True)
    
    # Basic statistics
    stats = {
        'total_samples': len(df),
        'unique_compounds': df['SMILES'].nunique(),
        'unique_targets': df['Target_Sequence'].nunique(),
        'affinity_stats': {
            'mean': float(df['Affinity'].mean()),
            'std': float(df['Affinity'].std()),
            'min': float(df['Affinity'].min()),
            'max': float(df['Affinity'].max()),
            'median': float(df['Affinity'].median())
        },
        'sequence_length_stats': {
            'mean': float(df['Target_Sequence'].str.len().mean()),
            'std': float(df['Target_Sequence'].str.len().std()),
            'min': int(df['Target_Sequence'].str.len().min()),
            'max': int(df['Target_Sequence'].str.len().max())
        },
        'smiles_length_stats': {
            'mean': float(df['SMILES'].str.len().mean()),
            'std': float(df['SMILES'].str.len().std()),
            'min': int(df['SMILES'].str.len().min()),
            'max': int(df['SMILES'].str.len().max())
        }
    }
    
    # Save statistics
    import json
    with open(analysis_dir / 'data_statistics.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    # Create plots
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Set style
        plt.style.use('seaborn-v0_8')
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('BindingDB Data Analysis', fontsize=16, fontweight='bold')
        
        # Affinity distribution
        axes[0, 0].hist(df['Affinity'], bins=50, alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Affinity Distribution')
        axes[0, 0].set_xlabel('Affinity (pKd)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Protein length distribution
        protein_lengths = df['Target_Sequence'].str.len()
        axes[0, 1].hist(protein_lengths, bins=50, alpha=0.7, edgecolor='black', color='green')
        axes[0, 1].set_title('Protein Length Distribution')
        axes[0, 1].set_xlabel('Sequence Length')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)
        
        # SMILES length distribution
        smiles_lengths = df['SMILES'].str.len()
        axes[0, 2].hist(smiles_lengths, bins=50, alpha=0.7, edgecolor='black', color='red')
        axes[0, 2].set_title('SMILES Length Distribution')
        axes[0, 2].set_xlabel('SMILES Length')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].grid(True, alpha=0.3)
        
        # Top targets by frequency
        top_targets = df['Target_Sequence'].value_counts().head(10)
        axes[1, 0].barh(range(len(top_targets)), top_targets.values)
        axes[1, 0].set_title('Top 10 Most Frequent Targets')
        axes[1, 0].set_xlabel('Frequency')
        axes[1, 0].set_yticks(range(len(top_targets)))
        axes[1, 0].set_yticklabels([f'Target {i+1}' for i in range(len(top_targets))])
        
        # Affinity vs Protein Length scatter
        sample_indices = np.random.choice(len(df), min(5000, len(df)), replace=False)
        sample_df = df.iloc[sample_indices]
        
        axes[1, 1].scatter(sample_df['Target_Sequence'].str.len(), 
                          sample_df['Affinity'], alpha=0.6, s=10)
        axes[1, 1].set_title('Affinity vs Protein Length')
        axes[1, 1].set_xlabel('Protein Length')
        axes[1, 1].set_ylabel('Affinity (pKd)')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Affinity vs SMILES Length scatter
        axes[1, 2].scatter(sample_df['SMILES'].str.len(), 
                          sample_df['Affinity'], alpha=0.6, s=10, color='red')
        axes[1, 2].set_title('Affinity vs SMILES Length')
        axes[1, 2].set_xlabel('SMILES Length')
        axes[1, 2].set_ylabel('Affinity (pKd)')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(analysis_dir / 'data_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Data analysis plots saved to {analysis_dir}")
        
    except Exception as e:
        logger.warning(f"Failed to create analysis plots: {e}")
    
    # Log statistics
    logger.info("Data Statistics:")
    logger.info(f"  Total samples: {stats['total_samples']:,}")
    logger.info(f"  Unique compounds: {stats['unique_compounds']:,}")
    logger.info(f"  Unique targets: {stats['unique_targets']:,}")
    logger.info(f"  Affinity range: {stats['affinity_stats']['min']:.2f} - {stats['affinity_stats']['max']:.2f}")
    logger.info(f"  Mean affinity: {stats['affinity_stats']['mean']:.2f} ± {stats['affinity_stats']['std']:.2f}")


def visualize_sample_molecules(df: pd.DataFrame, output_dir: str, n_samples: int, logger):
    """Visualize sample molecules."""
    logger.info(f"Creating molecular structure visualizations for {n_samples} samples...")
    
    mol_dir = Path(output_dir) / 'molecules'
    mol_dir.mkdir(exist_ok=True)
    
    # Sample diverse molecules
    sample_indices = np.random.choice(len(df), min(n_samples, len(df)), replace=False)
    sample_df = df.iloc[sample_indices]
    
    successful_visualizations = 0
    
    for i, (idx, row) in enumerate(sample_df.iterrows()):
        try:
            smiles = row['SMILES']
            affinity = row['Affinity']
            
            # Create molecule visualization
            img_path = mol_dir / f'molecule_{i+1}_pKd_{affinity:.2f}.png'
            
            result = plot_molecular_structure(
                smiles, 
                title=f"Molecule {i+1} (pKd: {affinity:.2f})",
                save_path=str(img_path)
            )
            
            if result:
                successful_visualizations += 1
                
        except Exception as e:
            logger.warning(f"Failed to visualize molecule {i+1}: {e}")
    
    logger.info(f"Successfully created {successful_visualizations}/{n_samples} molecular visualizations")


def create_data_splits(df: pd.DataFrame, args, output_dir: str, logger):
    """Create train/validation/test splits."""
    logger.info("Creating data splits...")
    
    # Verify split ratios sum to 1.0
    total_split = args.train_split + args.val_split + args.test_split
    if abs(total_split - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_split}")
    
    # Create data module for splitting
    config = {
        'train_split': args.train_split,
        'val_split': args.val_split,
        'test_split': args.test_split,
        'batch_size': 8,
        'num_workers': args.n_jobs,
        'max_protein_length': args.max_protein_length,
        'max_smiles_length': args.max_smiles_length,
        'cache_dir': os.path.join(args.data_dir, 'cache')
    }
    
    # Save processed data first
    processed_path = os.path.join(output_dir, 'bindingdb_processed.csv')
    df.to_csv(processed_path, index=False)
    
    # Create splits using data module
    data_module = DTADataModule(processed_path, config)
    train_dataset, val_dataset, test_dataset = data_module.get_datasets()
    
    logger.info("Data splits created:")
    logger.info(f"  Training: {len(train_dataset):,} samples")
    logger.info(f"  Validation: {len(val_dataset):,} samples")
    logger.info(f"  Test: {len(test_dataset):,} samples")
    
    return processed_path


def main():
    """Main preprocessing function."""
    # Parse arguments
    args = parse_arguments()
    
    # Setup
    setup_directories(args)
    setup_memory_optimization({'memory_fraction': 0.8})
    
    # Setup logging
    logger = setup_logger(
        name='DataPreprocessing',
        log_file=f'./logs/preprocessing_{int(time.time())}.log',
        level=args.log_level
    )
    
    logger.info("="*60)
    logger.info("ENHANCED DTA DATA PREPROCESSING")
    logger.info("="*60)
    logger.info(f"Arguments: {vars(args)}")
    
    # Set random seed
    np.random.seed(args.seed)
    
    try:
        # Step 1: Download data (if requested)
        if args.download:
            tsv_paths = download_data(args, logger)
        else:
            # Look for existing data
            raw_dir = os.path.join(args.data_dir, 'raw')
            tsv_paths = list(Path(raw_dir).glob('*.tsv'))
            
            if not tsv_paths:
                logger.error("No TSV files found and --download not specified")
                logger.info("Use --download to download fresh data from BindingDB")
                return 1
            
            tsv_paths = [str(p) for p in tsv_paths]
            logger.info(f"Found {len(tsv_paths)} existing TSV files")
        
        # Step 2: Load configuration
        if os.path.exists(args.config):
            config = load_config(args.config)
            logger.info(f"Loaded configuration from {args.config}")
        else:
            config = {}
            logger.info("Using default configuration")
        
        # Step 3: Preprocess data
        preprocessing_config = create_preprocessing_config(args)
        preprocessor = DTAPreprocessor(preprocessing_config)
        
        logger.info("Starting data preprocessing pipeline...")
        start_time = time.time()
        
        processed_path = preprocessor.process_pipeline(tsv_paths, 
                                                     os.path.join(args.output_dir, 'bindingdb_processed.csv'))
        
        processing_time = time.time() - start_time
        logger.info(f"Preprocessing completed in {processing_time:.2f} seconds")
        
        # Step 4: Load processed data for analysis
        df = pd.read_csv(processed_path)
        logger.info(f"Loaded processed data: {len(df):,} samples")
        
        # Step 5: Create analysis
        if args.create_analysis:
            analyze_data(df, args.output_dir, logger)
        
        # Step 6: Visualize sample molecules
        if args.sample_molecules > 0:
            visualize_sample_molecules(df, args.output_dir, args.sample_molecules, logger)
        
        # Step 7: Create data splits
        final_processed_path = create_data_splits(df, args, args.output_dir, logger)
        
        # Step 8: Final summary
        logger.info("="*60)
        logger.info("PREPROCESSING SUMMARY")
        logger.info("="*60)
        logger.info(f"Input files: {len(tsv_paths)}")
        logger.info(f"Final dataset size: {len(df):,} samples")
        logger.info(f"Unique compounds: {df['SMILES'].nunique():,}")
        logger.info(f"Unique targets: {df['Target_Sequence'].nunique():,}")
        logger.info(f"Processed data saved to: {final_processed_path}")
        logger.info(f"Total processing time: {processing_time:.2f} seconds")
        logger.info("="*60)
        
        # Memory usage
        log_memory_usage(logger, "Final")
        
        return 0
        
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())
