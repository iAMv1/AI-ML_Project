"""
Enhanced DoubleSG-DTA Model for 8GB VRAM
Optimized version of DoubleSG-DTA with memory-efficient components.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
import logging
from typing import Dict, List, Tuple, Optional


class EnhancedGINConv(nn.Module):
    """Enhanced GIN convolution with squeeze-and-excitation."""
    
    def __init__(self, input_dim: int, hidden_dim: int, reduction_ratio: int = 4):
        super().__init__()
        
        # GIN layer
        self.gin = GINConv(nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim)
        ))
        
        # Squeeze-and-Excitation block
        self.se_block = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(hidden_dim, hidden_dim // reduction_ratio, 1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim // reduction_ratio, hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x, edge_index, batch=None):
        # GIN convolution
        x = self.gin(x, edge_index)
        
        # Apply squeeze-and-excitation if we have batch info
        if batch is not None:
            # Group by batch for SE attention
            unique_batches = torch.unique(batch)
            enhanced_x = []
            
            for b in unique_batches:
                mask = batch == b
                batch_x = x[mask].unsqueeze(0).transpose(1, 2)  # [1, hidden_dim, num_nodes]
                
                # Apply SE block
                se_weights = self.se_block(batch_x)  # [1, hidden_dim, 1]
                enhanced_batch_x = batch_x * se_weights
                enhanced_x.append(enhanced_batch_x.squeeze(0).transpose(0, 1))
            
            x = torch.cat(enhanced_x, dim=0)
        
        return F.relu(x)


class EnhancedProteinCNN(nn.Module):
    """Enhanced protein CNN with attention mechanism."""
    
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 3):
        super().__init__()
        
        self.conv_layers = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        
        # First layer
        self.conv_layers.append(nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=8, padding=4),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.MaxPool1d(2)
        ))
        
        # Additional layers
        for i in range(num_layers - 1):
            self.conv_layers.append(nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=5, padding=2),
                nn.BatchNorm1d(hidden_dim * 2),
                nn.ReLU(),
                nn.MaxPool1d(2)
            ))
            
            # Attention layer
            self.attention_layers.append(nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Conv1d(hidden_dim * 2, hidden_dim * 2 // 4, 1),
                nn.ReLU(),
                nn.Conv1d(hidden_dim * 2 // 4, hidden_dim * 2, 1),
                nn.Sigmoid()
            ))
            
            hidden_dim *= 2
        
        self.final_pool = nn.AdaptiveAvgPool1d(1)
        self.output_dim = hidden_dim
    
    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]
        x = x.transpose(1, 2)  # [batch_size, input_dim, seq_len]
        
        for i, conv_layer in enumerate(self.conv_layers):
            x = conv_layer(x)
            
            # Apply attention if available
            if i < len(self.attention_layers):
                attention = self.attention_layers[i](x)
                x = x * attention
        
        x = self.final_pool(x)  # [batch_size, hidden_dim, 1]
        x = x.squeeze(-1)       # [batch_size, hidden_dim]
        
        return x


class CrossAttentionFusion(nn.Module):
    """Cross-attention mechanism for drug-protein interaction modeling."""
    
    def __init__(self, drug_dim: int, protein_dim: int, hidden_dim: int):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # Query, Key, Value projections
        self.drug_query = nn.Linear(drug_dim, hidden_dim)
        self.protein_key = nn.Linear(protein_dim, hidden_dim)
        self.protein_value = nn.Linear(protein_dim, hidden_dim)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, drug_emb, protein_emb):
        # drug_emb: [batch_size, drug_dim]
        # protein_emb: [batch_size, protein_dim]
        
        batch_size = drug_emb.size(0)
        
        Q = self.drug_query(drug_emb)       # [batch_size, hidden_dim]
        K = self.protein_key(protein_emb)   # [batch_size, hidden_dim]
        V = self.protein_value(protein_emb) # [batch_size, hidden_dim]
        
        # Compute attention scores
        scores = torch.bmm(Q.unsqueeze(1), K.unsqueeze(2))  # [batch_size, 1, 1]
        scores = scores / (self.hidden_dim ** 0.5)
        attention_weights = F.softmax(scores, dim=-1)
        
        # Apply attention
        attended = attention_weights * V.unsqueeze(1)  # [batch_size, 1, hidden_dim]
        attended = attended.squeeze(1)  # [batch_size, hidden_dim]
        
        # Output projection
        output = self.output_proj(attended)
        output = self.dropout(output)
        
        return output

class DoubleSGEnhanced(nn.Module):
    """Enhanced DoubleSG-DTA model optimized for 8GB VRAM."""
    
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Model dimensions
        self.drug_input_dim = config.get('drug_input_dim', 78)
        self.protein_input_dim = config.get('protein_input_dim', 26)
        self.hidden_dim = config.get('hidden_dim', 128)
        self.num_gnn_layers = config.get('num_gnn_layers', 2)
        self.dropout = config.get('dropout', 0.2)
        
        # Initialize components
        self._build_drug_encoder()
        self._build_protein_encoder()
        self._build_fusion_layer()
        self._build_predictor()
        
        self.logger.info(f"DoubleSG Enhanced initialized with {self.get_num_parameters():,} parameters")
    
    def _build_drug_encoder(self):
        """Build drug graph encoder."""
        self.drug_convs = nn.ModuleList()
        
        # First layer
        self.drug_convs.append
        (
            EnhancedGINConv(self.drug_input_dim, self.hidden_dim)
        )
        
        # Additional layers
        for _ in range(self.num_gnn_layers - 1):
            self.drug_convs.append
            (
                EnhancedGINConv(self.hidden_dim, self.hidden_dim)
            )
        
        # Graph pooling
        self.drug_pool = nn.Sequential
        (
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),  # concat mean + max pooling
            nn.ReLU(),
            nn.Dropout(self.dropout)
        )
    
    def _build_protein_encoder(self):
        """Build protein sequence encoder."""
        self.protein_encoder = EnhancedProteinCNN(
            input_dim=self.protein_input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=3
        )
    
    def _build_fusion_layer(self):
        """Build drug-protein fusion layer."""
        protein_output_dim = self.protein_encoder.output_dim
        
        self.fusion = CrossAttentionFusion(
            drug_dim=self.hidden_dim,
            protein_dim=protein_output_dim,
            hidden_dim=self.hidden_dim
        )
    
    def _build_predictor(self):
        """Build final prediction layer."""
        # Combined features: drug + protein + cross-attention
        combined_dim = self.hidden_dim * 3
        
        self.predictor = nn.Sequential(
            nn.Linear(combined_dim, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.LayerNorm(self.hidden_dim * 2),
            
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.LayerNorm(self.hidden_dim),
            
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            
            nn.Linear(self.hidden_dim // 2, 1)
        )
    
    def encode_drug(self, drug_data):
        """Encode drug molecular graphs.
        
        Args:
            drug_data: PyTorch Geometric batch of drug graphs
            
        Returns:
            Drug embeddings
        """
        x, edge_index, batch = drug_data.x, drug_data.edge_index, drug_data.batch
        
        # Apply GNN layers
        for conv in self.drug_convs:
            x = conv(x, edge_index, batch)
        
        # Graph-level pooling (mean + max)
        mean_pool = global_mean_pool(x, batch)
        max_pool = global_max_pool(x, batch)
        
        # Combine pooling results
        drug_emb = torch.cat([mean_pool, max_pool], dim=1)
        drug_emb = self.drug_pool(drug_emb)
        
        return drug_emb
    
    def encode_protein(self, protein_seq):
        """Encode protein sequences.
        
        Args:
            protein_seq: Protein sequence tensor [batch_size, seq_len, features]
            
        Returns:
            Protein embeddings
        """
        return self.protein_encoder(protein_seq)
    
    def forward(self, drug_data, protein_seq):
        """Forward pass.
        
        Args:
            drug_data: PyTorch Geometric batch of drug graphs
            protein_seq: Protein sequence tensor
            
        Returns:
            Predicted binding affinities
        """
        # Encode drug and protein
        drug_emb = self.encode_drug(drug_data)      # [batch_size, hidden_dim]
        protein_emb = self.encode_protein(protein_seq)  # [batch_size, protein_output_dim]
        
        # Cross-attention fusion
        fusion_emb = self.fusion(drug_emb, protein_emb)  # [batch_size, hidden_dim]
        
        # Combine all features
        combined_features = torch.cat([drug_emb, protein_emb, fusion_emb], dim=1)
        
        # Final prediction
        affinity = self.predictor(combined_features)
        
        return affinity
    
    def get_num_parameters(self):
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def save_model(self, save_path: str):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': self.config,
            'num_parameters': self.get_num_parameters()
        }
        torch.save(checkpoint, save_path)
        self.logger.info(f"Model saved to {save_path}")
    
    def load_model(self, load_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(load_path, map_location='cpu')
        self.load_state_dict(checkpoint['model_state_dict'])
        self.logger.info(f"Model loaded from {load_path}")


def create_doublesg_enhanced(config: Dict) -> DoubleSGEnhanced:
    """Factory function to create enhanced DoubleSG model.
    
    Args:
        config: Model configuration
        
    Returns:
        DoubleSG Enhanced model instance
    """
    return DoubleSGEnhanced(config)


# Example usage
if __name__ == "__main__":
    config = {
        'drug_input_dim': 78,
        'protein_input_dim': 26,
        'hidden_dim': 128,
        'num_gnn_layers': 2,
        'dropout': 0.2
    }
    
    model = create_doublesg_enhanced(config)
    print(f"Model parameters: {model.get_num_parameters():,}")
    
    # Create dummy data for testing
    from torch_geometric.data import Data, Batch
    
    # Dummy drug data
    drug1 = Data(x=torch.randn(10, 78), edge_index=torch.randint(0, 10, (2, 20)))
    drug2 = Data(x=torch.randn(8, 78), edge_index=torch.randint(0, 8, (2, 16)))
    drug_batch = Batch.from_data_list([drug1, drug2])
    
    # Dummy protein data
    protein_seq = torch.randn(2, 100, 26)
    
    # Forward pass
    with torch.no_grad():
        output = model(drug_batch, protein_seq)
        print(f"Output shape: {output.shape}")
