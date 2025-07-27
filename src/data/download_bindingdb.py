"""BindingDB data downloader and parser"""

import os
import requests
import pandas as pd
import zipfile
from pathlib import Path
from typing import Optional, Dict, Any
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)


class BindingDBDownloader:
    """Download and parse BindingDB data"""
    
    BINDINGDB_URLS = {
        'curated': "https://www.bindingdb.org/bind/downloads/BindingDB_All_202401_tsv.zip", # Same file, will filter
    }
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def download_data(self, force_download: bool = False) -> Path:
        """Point to the local BindingDB data file."""
        zip_path = self.data_dir / "BindingDB_All_202507_tsv.zip"

        if not zip_path.exists():
            logger.error(f"Local file not found at: {zip_path}")
            raise FileNotFoundError(
                "Please make sure 'BindingDB_All_202507_tsv.zip' is placed in the 'data/raw' directory."
            )

        logger.info(f"Using local BindingDB data from {zip_path}")
        return zip_path
    
    # def download_data(self, force_download: bool = False) -> Path:
    #     """Download BindingDB data if not already present"""
    #     zip_path = self.data_dir / "bindingdb_all.zip"

    #     if zip_path.exists() and not force_download:
    #         logger.info(f"BindingDB data already exists at {zip_path}")
    #         return zip_path

    #     logger.info("Downloading BindingDB data...")
    #     response = requests.get(self.BINDINGDB_URLS['curated'], stream=True)
    #     response.raise_for_status()

    #     total_size = int(response.headers.get('content-length', 0))

    #     with open(zip_path, 'wb') as f, tqdm(
    #         desc="Downloading",
    #         total=total_size,
    #         unit='B',
    #         unit_scale=True,
    #         unit_divisor=1024,
    #     ) as pbar:
    #         for chunk in response.iter_content(chunk_size=8192):
    #             if chunk:
    #                 f.write(chunk)
    #                 pbar.update(len(chunk))

    #     logger.info(f"Downloaded BindingDB data to {zip_path}")
    #     return zip_path    
    
    def extract_data(self, zip_path: Path) -> Path:
        """Extract the downloaded zip file"""
        extract_dir = self.data_dir / "bindingdb_extracted"
        extract_dir.mkdir(exist_ok=True)
        
        logger.info("Extracting BindingDB data...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
            
        # Find the main TSV file
        tsv_files = list(extract_dir.glob("*.tsv"))
        if not tsv_files:
            raise FileNotFoundError("No TSV files found in extracted data")
            
        main_file = tsv_files[0]  # Usually BindingDB_All.tsv
        logger.info(f"Extracted data to {main_file}")
        return main_file
        
    def parse_data(self, tsv_path: Path, output_path: Optional[Path] = None) -> pd.DataFrame:
        """Parse BindingDB TSV data and filter for relevant entries"""
        if output_path is None:
            output_path = self.data_dir / "bindingdb_parsed.csv"
            
        logger.info("Parsing BindingDB data...")
        
        # Read in chunks due to large file size
        chunk_size = 10000
        chunks = []
        
        for chunk in tqdm(pd.read_csv(tsv_path, sep='\t', chunksize=chunk_size, low_memory=False),
                         desc="Processing chunks"):
            # Filter for relevant columns and data quality
            filtered_chunk = self._filter_chunk(chunk)
            if not filtered_chunk.empty:
                chunks.append(filtered_chunk)
                
        if not chunks:
            raise ValueError("No valid data found after filtering")
            
        df = pd.concat(chunks, ignore_index=True)
        
        # Additional processing
        df = self._process_dataframe(df)
        
        # Save processed data
        df.to_csv(output_path, index=False)
        logger.info(f"Saved parsed data to {output_path} ({len(df)} entries)")
        
        return df
        
    def _filter_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Filter chunk for relevant data"""
        # Key columns we need
        required_cols = [
            'UniProt (SwissProt) Primary ID of Target Chain',
            'BindingDB Target Chain Sequence',
            'Ligand SMILES',
            'IC50 (nM)',
            'Ki (nM)',
            'Kd (nM)'
        ]
        
        # Check if required columns exist
        available_cols = [col for col in required_cols if col in chunk.columns]
        if len(available_cols) < 3:  # Need at least protein, ligand, and one affinity measure
            return pd.DataFrame()
            
        # Filter for entries with required data
        filtered = chunk[available_cols].copy()
        
        # Remove entries without protein sequence or SMILES
        filtered = filtered.dropna(subset=[
            'BindingDB Target Chain Sequence',
            'Ligand SMILES'
        ])
        
        # Remove entries without any affinity measurement
        affinity_cols = ['IC50 (nM)', 'Ki (nM)', 'Kd (nM)']
        available_affinity = [col for col in affinity_cols if col in filtered.columns]
        if available_affinity:
            filtered = filtered.dropna(subset=available_affinity, how='all')
            
        return filtered
        
    def _process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process the combined dataframe"""
        # Standardize column names
        column_mapping = {
            'UniProt (SwissProt) Primary ID of Target Chain': 'uniprot_id',
            'BindingDB Target Chain Sequence': 'protein_sequence',
            'Ligand SMILES': 'smiles',
            'IC50 (nM)': 'ic50_nm',
            'Ki (nM)': 'ki_nm',
            'Kd (nM)': 'kd_nm'
        }
        
        df = df.rename(columns=column_mapping)
        
        # Convert affinity values to numeric
        affinity_cols = ['ic50_nm', 'ki_nm', 'kd_nm']
        for col in affinity_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
        # Create a unified affinity measure (prefer Ki > Kd > IC50)
        df['affinity_nm'] = df.get('ki_nm', df.get('kd_nm', df.get('ic50_nm')))
        
        # Filter for reasonable affinity values (1 nM to 10 mM)
        df = df[(df['affinity_nm'] >= 1) & (df['affinity_nm'] <= 10_000_000)]
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['protein_sequence', 'smiles'])
        
        # Filter protein sequences (reasonable length)
        df = df[(df['protein_sequence'].str.len() >= 50) & 
                (df['protein_sequence'].str.len() <= 2000)]
        
        return df
    
    def get_subset_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about available BindingDB subsets"""
        return {
            'curated': {
                'description': 'Curated BindingDB entries with high-quality annotations',
                'size_mb': 500
            },
            'covid19': {
                'description': 'COVID-19 related drug-target interactions',
                'size_mb': 500
            },
            'pubchem': {
                'description': 'PubChem-derived drug-target interactions',
                'size_mb': 500
            }
        }
    
    def download_subset(self, subset: str) -> str:
        """Download a specific BindingDB subset"""
        if subset not in self.BINDINGDB_URLS:
            raise ValueError(f"Unknown subset: {subset}. Available: {list(self.BINDINGDB_URLS.keys())}")
        
        # For now, all subsets use the same file
        zip_path = self.download_data()
        tsv_path = self.extract_data(zip_path)
        
        # Create subset-specific file
        subset_path = self.data_dir / f"bindingdb_{subset}.tsv"
        
        # For simplicity, just copy the main file for now
        # In a real implementation, you'd filter based on subset criteria
        import shutil
        shutil.copy2(tsv_path, subset_path)
        
        return str(subset_path)
        
    def download_and_process(self, force_download: bool = False) -> pd.DataFrame:
        """Complete pipeline: download, extract, and process BindingDB data"""
        zip_path = self.download_data(force_download)
        tsv_path = self.extract_data(zip_path)
        df = self.parse_data(tsv_path)
        return df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Download and process BindingDB data")
    parser.add_argument("--data-dir", default="data/raw", help="Data directory")
    parser.add_argument("--force-download", action="store_true", help="Force re-download")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    downloader = BindingDBDownloader(args.data_dir)
    df = downloader.download_and_process(args.force_download)
    
    print(f"Successfully processed {len(df)} BindingDB entries")