#!/usr/bin/env python3
"""
Data Download Script for Enhanced DTA Project
Downloads and preprocesses BindingDB subsets for 8GB VRAM setup.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.download_bindingdb import BindingDBDownloader
from data.preprocessor import DTAPreprocessor
import yaml


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/download_data.log'),
            logging.StreamHandler()
        ]
    )


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Download and preprocess BindingDB data")
    parser.add_argument("--config", default="config/training_configs.yaml",
                       help="Path to configuration file")
    parser.add_argument("--data-dir", default="./data",
                       help="Data directory")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    parser.add_argument("--force-download", action="store_true",
                       help="Force re-download even if files exist")
    
    args = parser.parse_args()
    
    # Setup logging
    os.makedirs("logs", exist_ok=True)
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting BindingDB data download and preprocessing...")
    
    # Load configuration
    config = load_config(args.config)
    data_config = config.get('data', {})
    
    # Initialize downloader
    raw_dir = os.path.join(args.data_dir, "raw")
    downloader = BindingDBDownloader(raw_dir)
    
    # Download subsets
    logger.info("Downloading BindingDB subsets...")
    tsv_paths = []
    
    subsets = data_config.get('bindingdb_subsets', [
        'BindingDB_BindingDB_Articles_202507_tsv.zip',
        'BindingDB_Covid-19_202507_tsv.zip', 
        'BindingDB_PubChem_202507_tsv.zip'
    ])
    
    for subset_file in subsets:
        subset_name = subset_file.split('_')[1].split('-')[0].lower()
        if subset_name == 'bindingdb':
            subset_name = 'curated'
        
        try:
            tsv_path = downloader.download_subset(subset_name)
            tsv_paths.append(tsv_path)
            logger.info(f"Downloaded {subset_name}: {tsv_path}")
        except Exception as e:
            logger.error(f"Failed to download {subset_name}: {e}")
    
    if not tsv_paths:
        logger.error("No datasets downloaded successfully!")
        return 1
    
    # Preprocess data
    logger.info("Starting data preprocessing...")
    
    preprocessing_config = {
        'max_protein_length': data_config.get('filtering', {}).get('max_protein_length', 1000),
        'max_smiles_length': data_config.get('filtering', {}).get('max_smiles_length', 100),
        'min_affinity': data_config.get('filtering', {}).get('min_affinity', 0.0),
        'max_affinity': data_config.get('filtering', {}).get('max_affinity', 15.0),
        'normalize_affinity': data_config.get('preprocessing', {}).get('normalize_affinity', True),
        'remove_duplicates': data_config.get('preprocessing', {}).get('remove_duplicates', True)
    }
    
    preprocessor = DTAPreprocessor(preprocessing_config)
    
    # Process data
    processed_dir = os.path.join(args.data_dir, "processed")
    os.makedirs(processed_dir, exist_ok=True)
    
    output_path = os.path.join(processed_dir, "bindingdb_processed.csv")
    
    try:
        final_path = preprocessor.process_pipeline(tsv_paths, output_path)
        logger.info(f"Data preprocessing completed: {final_path}")
        
        # Print final statistics
        import pandas as pd
        df = pd.read_csv(final_path)
        
        print("\n" + "="*50)
        print("DATA DOWNLOAD AND PREPROCESSING SUMMARY")
        print("="*50)
        print(f"Total samples: {len(df):,}")
        print(f"Unique compounds: {df['SMILES'].nunique():,}")
        print(f"Unique targets: {df['Target_Sequence'].nunique():,}")
        print(f"Affinity range: {df['Affinity'].min():.2f} - {df['Affinity'].max():.2f}")
        print(f"Output file: {final_path}")
        print(f"File size: {os.path.getsize(final_path) / 1024**2:.1f} MB")
        print("="*50)
        
        logger.info("Data download and preprocessing completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"Data preprocessing failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
