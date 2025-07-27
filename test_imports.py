#!/usr/bin/env python3
"""Quick import test for key dependencies"""

import sys
print(f"Python version: {sys.version}")

# Test key imports
test_imports = [
    'torch', 'numpy', 'pandas', 'matplotlib', 'sklearn', 
    'transformers', 'rdkit', 'scipy', 'seaborn', 'plotly'
]

for module in test_imports:
    try:
        __import__(module)
        print(f"✅ {module}")
    except ImportError as e:
        print(f"❌ {module}: {e}")

# Test CUDA
try:
    import torch
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
except:
    print("❌ CUDA check failed")