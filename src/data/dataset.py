"""
PyTorch Dataset Classes for Enhanced DTA Project
Memory-efficient dataset handling for 8GB VRAM constraint.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import logging
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import pickle
import os


class DTADataset(Dataset):
    """Main dataset class for drug-target affinity prediction."""
    
    def __init__(self, data_path: str, config: Dict, split: str = 'train'):
        """Initialize dataset.
        
        Args:
            data_path: Path to processed CSV file
            config: Dataset configuration
            split: Dataset split ('train', 'val', 'test')
        """
        self.config = config
        self.split = split
        self.logger = logging.getLogger(__name__)
        
        # Load data
        self.df = pd.read_csv(data_path)
        self.logger.info(f"Loaded {len(self.df)} samples for {split} split")
        
        # Configuration parameters
        self.max_protein_length = config.get('max_protein_length', 1000)
        self.max_smiles_length = config.get('max_smiles_length', 100)
        
        # Preprocessing
        self._preprocess_data()
        
        # Cache for processed data
        self.cache_dir = config.get('cache_dir', './data/cache')
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # Load or create cached molecular graphs
        self.drug_graphs = self._load_or_create_drug_graphs()
        self.protein_encodings = self._load_or_create_protein_encodings()
    
    def _preprocess_data(self):
        """Preprocess data for memory efficiency."""
        initial_len = len(self.df)
        
        # Remove entries with missing data
        self.df = self.df.dropna(subset=['SMILES', 'Target_Sequence', 'Affinity'])
        
        # Apply length filters
        self.df = self.df[
            (self.df['SMILES'].str.len() <= self.max_smiles_length) &
            (self.df['Target_Sequence'].str.len() <= self.max_protein_length)
        ]
        
        # Reset index
        self.df = self.df.reset_index(drop=True)
        
        self.logger.info(f"Preprocessed data: {initial_len} -> {len(self.df)} samples")
    
    def _smiles_to_graph(self, smiles: str) -> Optional[Data]:
        """Convert SMILES to PyTorch Geometric graph.
        
        Args:
            smiles: SMILES string
            
        Returns:
            PyTorch Geometric Data object or None if invalid
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            
            # Atom features
            atom_features = []
            for atom in mol.GetAtoms():
                features = [
                    atom.GetAtomicNum(),
                    atom.GetDegree(),
                    atom.GetFormalCharge(),
                    atom.GetHybridization().real,
                    int(atom.GetIsAromatic()),
                    atom.GetNumRadicalElectrons(),
                    atom.GetTotalNumHs(),
                    int(atom.IsInRing()),
                    atom.GetMass(),
                ]
                # Pad to 78 features (original DoubleSG-DTA dimension)
                features.extend([0] * (78 - len(features)))
                atom_features.append(features[:78])
            
            # Edge connectivity
            edge_indices = []
            for bond in mol.GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()
                edge_indices.extend([[i, j], [j, i]])  # Undirected graph
            
            # Convert to tensors
            x = torch.tensor(atom_features, dtype=torch.float32)
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            
            # Handle molecules with no bonds
            if edge_index.numel() == 0:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            
            return Data(x=x, edge_index=edge_index)
            
        except Exception as e:
            self.logger.warning(f"Failed to convert SMILES {smiles}: {e}")
            return None
    
    def _load_or_create_drug_graphs(self) -> List[Optional[Data]]:
        """Load or create drug molecular graphs."""
        cache_path = os.path.join(self.cache_dir, f'{self.split}_drug_graphs.pkl')
        
        if os.path.exists(cache_path):
            self.logger.info(f"Loading cached drug graphs from {cache_path}")
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        
        self.logger.info("Creating drug graphs...")
        drug_graphs = []
        
        for i, smiles in enumerate(self.df['SMILES']):
            if i % 1000 == 0:
                self.logger.info(f"Processed {i}/{len(self.df)} molecules")
            
            graph = self._smiles_to_graph(smiles)
            drug_graphs.append(graph)
        
        # Save to cache
        with open(cache_path, 'wb') as f:
            pickle.dump(drug_graphs, f)
        
        self.logger.info(f"Created and cached {len(drug_graphs)} drug graphs")
        return drug_graphs
    
    def _protein_to_encoding(self, sequence: str) -> torch.Tensor:
        """Convert protein sequence to numerical encoding.
        
        Args:
            sequence: Protein sequence string
            
        Returns:
            Encoded protein sequence tensor
        """
        # Amino acid mapping
        aa_to_idx = {
            'A': 1, 'R': 2, 'N': 3, 'D': 4, 'C': 5, 'Q': 6, 'E': 7, 'G': 8,
            'H': 9, 'I': 10, 'L': 11, 'K': 12, 'M': 13, 'F': 14, 'P': 15,
            'S': 16, 'T': 17, 'W': 18, 'Y': 19, 'V': 20, 'X': 21, 'U': 22,
            'B': 23, 'Z': 24, 'O': 25
        }
        
        # Convert sequence to indices
        sequence_indices = [aa_to_idx.get(aa, 0) for aa in sequence.upper()]
        
        # Pad or truncate to max length
        if len(sequence_indices) > self.max_protein_length:
            sequence_indices = sequence_indices[:self.max_protein_length]
        else:
            sequence_indices.extend([0] * (self.max_protein_length - len(sequence_indices)))
        
        # Convert to one-hot encoding (26 features for 26 possible amino acids + padding)
        encoding = torch.zeros(self.max_protein_length, 26)
        for i, idx in enumerate(sequence_indices):
            if idx > 0:
                encoding[i, idx] = 1.0
        
        return encoding
    
    def _load_or_create_protein_encodings(self) -> List[torch.Tensor]:
        """Load or create protein sequence encodings."""
        cache_path = os.path.join(self.cache_dir, f'{self.split}_protein_encodings.pkl')
        
        if os.path.exists(cache_path):
            self.logger.info(f"Loading cached protein encodings from {cache_path}")
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        
        self.logger.info("Creating protein encodings...")
        protein_encodings = []
        
        for i, sequence in enumerate(self.df['Target_Sequence']):
            if i % 1000 == 0:
                self.logger.info(f"Processed {i}/{len(self.df)} sequences")
            
            encoding = self._protein_to_encoding(sequence)
            protein_encodings.append(encoding)
        
        # Save to cache
        with open(cache_path, 'wb') as f:
            pickle.dump(protein_encodings, f)
        
        self.logger.info(f"Created and cached {len(protein_encodings)} protein encodings")
        return protein_encodings
    
    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get single data sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary containing sample data
        """
        row = self.df.iloc[idx]
        
        # Get drug graph
        drug_graph = self.drug_graphs[idx]
        if drug_graph is None:
            # Create dummy graph if molecular graph creation failed
            drug_graph = Data(
                x=torch.zeros(1, 78, dtype=torch.float32),
                edge_index=torch.empty((2, 0), dtype=torch.long)
            )
        
        # Get protein encoding
        protein_encoding = self.protein_encodings[idx]
        
        # Get affinity
        affinity = torch.tensor(row['Affinity'], dtype=torch.float32)
        
        return {
            'drug_graph': drug_graph,
            'protein_encoding': protein_encoding,
            'protein_sequence': row['Target_Sequence'],  # For ESM2 models
            'smiles': row['SMILES'],
            'affinity': affinity,
            'idx': idx
        }


def collate_dta_batch(batch: List[Dict]) -> Dict:
    """Custom collate function for DTA data.
    
    Args:
        batch: List of sample dictionaries
        
    Returns:
        Batched data dictionary
    """
    # Separate components
    drug_graphs = [item['drug_graph'] for item in batch]
    protein_encodings = [item['protein_encoding'] for item in batch]
    protein_sequences = [item['protein_sequence'] for item in batch]
    smiles = [item['smiles'] for item in batch]
    affinities = [item['affinity'] for item in batch]
    indices = [item['idx'] for item in batch]
    
    # Create batches
    drug_batch = Batch.from_data_list(drug_graphs)
    protein_batch = torch.stack(protein_encodings)
    affinity_batch = torch.stack(affinities)
    
    return {
        'drug_data': drug_batch,
        'protein_data': protein_batch,
        'protein_sequences': protein_sequences,
        'smiles': smiles,
        'affinities': affinity_batch,
        'indices': torch.tensor(indices)
    }


class DTADataModule:
    """Data module for managing train/val/test splits and data loaders."""
    
    def __init__(self, data_path: str, config: Dict):
        """Initialize data module.
        
        Args:
            data_path: Path to processed CSV file
            config: Data configuration
        """
        self.data_path = data_path
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Split configuration
        self.train_split = config.get('train_split', 0.8)
        self.val_split = config.get('val_split', 0.1)
        self.test_split = config.get('test_split', 0.1)
        
        # DataLoader configuration
        self.batch_size = config.get('batch_size', 8)
        self.num_workers = config.get('num_workers', 4)
        self.pin_memory = config.get('pin_memory', True)
        
        # Create splits
        self._create_splits()
    
    def _create_splits(self):
        """Create train/val/test splits."""
        # Load full dataset
        df = pd.read_csv(self.data_path)
        
        # Shuffle data
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Calculate split indices
        n_total = len(df)
        n_train = int(n_total * self.train_split)
        n_val = int(n_total * self.val_split)
        
        # Create splits
        train_df = df[:n_train]
        val_df = df[n_train:n_train + n_val]
        test_df = df[n_train + n_val:]
        
        # Save splits
        splits_dir = os.path.dirname(self.data_path).replace('processed', 'splits')
        os.makedirs(splits_dir, exist_ok=True)
        
        train_path = os.path.join(splits_dir, 'train.csv')
        val_path = os.path.join(splits_dir, 'val.csv')
        test_path = os.path.join(splits_dir, 'test.csv')
        
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        
        self.logger.info(f"Created splits: Train={len(train_df)}, "
                        f"Val={len(val_df)}, Test={len(test_df)}")
    
    def get_datasets(self) -> Tuple[DTADataset, DTADataset, DTADataset]:
        """Get train, val, test datasets.
        
        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        train_dataset = DTADataset(self.train_path, self.config, 'train')
        val_dataset = DTADataset(self.val_path, self.config, 'val')
        test_dataset = DTADataset(self.test_path, self.config, 'test')
        
        return train_dataset, val_dataset, test_dataset
    
    def get_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Get train, val, test data loaders.
        
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        train_dataset, val_dataset, test_dataset = self.get_datasets()
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_dta_batch,
            drop_last=True  # For stable batch processing
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_dta_batch
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_dta_batch
        )
        
        return train_loader, val_loader, test_loader


# Example usage
if __name__ == "__main__":
    config = {
        'max_protein_length': 1000,
        'max_smiles_length': 100,
        'batch_size': 8,
        'num_workers': 4,
        'train_split': 0.8,
        'val_split': 0.1,
        'test_split': 0.1,
        'cache_dir': './data/cache'
    }
    
    data_module = DTADataModule('./data/processed/bindingdb_processed.csv', config)
    train_loader, val_loader, test_loader = data_module.get_dataloaders()
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test a batch
    for batch in train_loader:
        print(f"Drug graphs batch size: {batch['drug_data'].num_graphs}")
        print(f"Protein data shape: {batch['protein_data'].shape}")
        print(f"Affinities shape: {batch['affinities'].shape}")
        break
