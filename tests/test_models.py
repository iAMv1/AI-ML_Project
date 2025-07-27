# Test models
"""
Test suite for model construction and output.
"""

import torch
import pytest
from src.models.esm2_lora import ESM2LoRAModel
from src.models.doublesg_enhanced import DoubleSGEnhanced

@pytest.fixture
def dummy_protein_seqs():
    return ["MKTFFVLLL", "GEMAGPEA"]

def test_esm2_lora_basic_forward(dummy_protein_seqs):
    config = {'model_name': 'facebook/esm2_t6_8M_UR50D'}
    model = ESM2LoRAModel(config)
    model.eval()
    outputs = model(dummy_protein_seqs)
    assert outputs.shape[0] == len(dummy_protein_seqs)

def test_doublesg_forward_shapes():
    config = {'drug_input_dim': 78, 'protein_input_dim': 26, 'hidden_dim': 64, 'num_gnn_layers': 2}
    model = DoubleSGEnhanced(config)
    from torch_geometric.data import Data, Batch
    d1 = Data(x=torch.randn(5, 78), edge_index=torch.randint(0, 5, (2, 8)))
    d2 = Data(x=torch.randn(7, 78), edge_index=torch.randint(0, 7, (2, 12)))
    batch = Batch.from_data_list([d1, d2])
    protein_seq = torch.randn(2, 100, 26)
    output = model(batch, protein_seq)
    assert output.shape[0] == 2  # batch size
