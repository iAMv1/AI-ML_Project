#!/usr/bin/env python3
"""Simple training test without Unicode"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

print("Starting training component test...")

# Test basic imports
print("Testing imports...")

try:
    import torch
    print(f"[OK] PyTorch version: {torch.__version__}")
    print(f"[OK] CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"[ERROR] PyTorch import failed: {e}")

try:
    from transformers import AutoModel, AutoTokenizer
    print("[OK] Transformers imported")
except Exception as e:
    print(f"[ERROR] Transformers import failed: {e}")

try:
    from peft import LoraConfig, get_peft_model
    print("[OK] PEFT imported")
except Exception as e:
    print(f"[ERROR] PEFT import failed: {e}")

# Test data loading
print("\nTesting data loading...")
data_path = "./data/processed/bindingdb_processed.csv"
if os.path.exists(data_path):
    import pandas as pd
    df = pd.read_csv(data_path)
    print(f"[OK] Data loaded: {len(df)} samples")
    print(f"[OK] Columns: {df.columns.tolist()}")
else:
    print(f"[ERROR] Data file not found: {data_path}")

# Test model creation
print("\nTesting model creation...")
try:
    from transformers import EsmModel, EsmTokenizer
    
    model_name = "facebook/esm2_t6_8M_UR50D"
    print(f"[INFO] Loading model: {model_name}")
    
    # Load tokenizer
    tokenizer = EsmTokenizer.from_pretrained(model_name)
    print("[OK] Tokenizer loaded")
    
    # Load model
    model = EsmModel.from_pretrained(model_name)
    print("[OK] ESM2 model loaded")
    
    # Test tokenization
    test_sequence = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWUSFGVLLLWEQALVDVGDSAQGVEQNWAMNPKMFTRLGVLPLPGYKYLVLDLTKGQIFVDAAVDLGIVDQSQQAYQEAFEISKKEMQPTHPIRLGLALNFSVFYYEILNSPEKACSLAKTAFDEAIAELDTLNEESYKDSTLIMQLLRDNLTLWTSENQGDEGDAGEGEN"
    
    inputs = tokenizer(test_sequence, return_tensors="pt", truncation=True, max_length=1000)
    print(f"[OK] Tokenization successful. Input shape: {inputs['input_ids'].shape}")
    
    # Test forward pass
    with torch.no_grad():
        outputs = model(**inputs)
        print(f"[OK] Forward pass successful. Output shape: {outputs.last_hidden_state.shape}")
    
except Exception as e:
    print(f"[ERROR] Model creation failed: {e}")
    import traceback
    traceback.print_exc()

print("\nTest completed!")