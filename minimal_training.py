#!/usr/bin/env python3
"""Minimal training example"""

import sys
import os
import torch
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def main():
    print("Starting minimal training example...")
    
    # Load data
    data_path = "./data/processed/bindingdb_processed.csv"
    if not os.path.exists(data_path):
        print(f"Data file not found: {data_path}")
        return
    
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} samples")
    
    # Simple neural network for testing
    import torch.nn as nn
    import torch.optim as optim
    
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 1)  # Simple linear layer
        
        def forward(self, x):
            return self.fc(x)
    
    # Create model
    model = SimpleModel()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("Model created successfully")
    
    # Create dummy data for testing
    X = torch.randn(len(df), 10)  # Random features
    y = torch.tensor(df['Affinity'].values, dtype=torch.float32).unsqueeze(1)
    
    print(f"Training data shape: X={X.shape}, y={y.shape}")
    
    # Simple training loop
    model.train()
    for epoch in range(3):
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch+1}/3, Loss: {loss.item():.4f}")
    
    print("Training completed successfully!")
    
    # Save model
    checkpoint_dir = "./checkpoints/test"
    os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(model.state_dict(), f"{checkpoint_dir}/simple_model.pth")
    print(f"Model saved to {checkpoint_dir}/simple_model.pth")

if __name__ == "__main__":
    main()