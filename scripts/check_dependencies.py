#!/usr/bin/env python3
"""
Dependency checker for Enhanced DTA Project
Checks if all required libraries are installed and compatible with Python 3.11
"""

import sys
import importlib
import subprocess
from typing import List, Dict, Tuple

def check_python_version():
    """Check if Python version is 3.11+"""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major != 3 or version.minor < 11:
        print("❌ Python 3.11+ required")
        return False
    else:
        print("✅ Python version OK")
        return True

def check_library(library_name: str, import_name: str = None) -> bool:
    """Check if a library can be imported"""
    if import_name is None:
        import_name = library_name
    
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"✅ {library_name}: {version}")
        return True
    except ImportError as e:
        print(f"❌ {library_name}: Not found - {e}")
        return False
    except Exception as e:
        print(f"⚠️  {library_name}: Import error - {e}")
        return False

def check_cuda():
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA: Available (version {torch.version.cuda})")
            print(f"   GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                memory_gb = props.total_memory / (1024**3)
                print(f"   GPU {i}: {props.name} ({memory_gb:.1f} GB)")
            return True
        else:
            print("❌ CUDA: Not available")
            return False
    except ImportError:
        print("❌ CUDA: PyTorch not installed")
        return False

def main():
    """Main dependency check"""
    print("=" * 60)
    print("Enhanced DTA Project - Dependency Check")
    print("=" * 60)
    
    # Check Python version
    python_ok = check_python_version()
    print()
    
    # Core dependencies
    core_deps = [
        ('torch', 'torch'),
        ('torchvision', 'torchvision'),
        ('torchaudio', 'torchaudio'),
        ('transformers', 'transformers'),
        ('peft', 'peft'),
        ('accelerate', 'accelerate'),
        ('bitsandbytes', 'bitsandbytes'),
        ('deepspeed', 'deepspeed'),
        ('torch-geometric', 'torch_geometric'),
        ('rdkit-pypi', 'rdkit'),
        ('numpy', 'numpy'),
        ('pandas', 'pandas'),
        ('scipy', 'scipy'),
        ('scikit-learn', 'sklearn'),
        ('matplotlib', 'matplotlib'),
        ('seaborn', 'seaborn'),
        ('plotly', 'plotly'),
        ('tensorboard', 'tensorboard'),
        ('wandb', 'wandb'),
        ('tqdm', 'tqdm'),
        ('pyyaml', 'yaml'),
        ('requests', 'requests'),
        ('biotite', 'biotite'),
        ('psutil', 'psutil'),
        ('py3Dmol', 'py3Dmol'),
        ('datasets', 'datasets'),
        ('tokenizers', 'tokenizers'),
        ('torchensemble', 'torchensemble'),
        ('black', 'black'),
        ('flake8', 'flake8'),
        ('pytest', 'pytest'),
        ('jupyter', 'jupyter'),
    ]
    
    print("Core Dependencies:")
    print("-" * 40)
    failed_deps = []
    
    for lib_name, import_name in core_deps:
        if not check_library(lib_name, import_name):
            failed_deps.append(lib_name)
    
    print()
    
    # Check CUDA
    print("CUDA Support:")
    print("-" * 40)
    cuda_ok = check_cuda()
    print()
    
    # Check built-in modules (these should always be available)
    print("Built-in Python Modules:")
    print("-" * 40)
    builtin_modules = [
        'os', 'sys', 'json', 'pickle', 'time', 'datetime', 'pathlib',
        'logging', 'argparse', 'contextlib', 'concurrent.futures',
        'collections', 'dataclasses', 'abc', 're', 'warnings',
        'base64', 'io', 'gc', 'zipfile', 'csv'
    ]
    
    builtin_failed = []
    for module in builtin_modules:
        if not check_library(f"builtin-{module}", module):
            builtin_failed.append(module)
    
    print()
    
    # Summary
    print("Summary:")
    print("-" * 40)
    
    if not python_ok:
        print("❌ Python version incompatible")
    
    if failed_deps:
        print(f"❌ Missing dependencies: {', '.join(failed_deps)}")
        print("\nTo install missing dependencies:")
        print("conda activate enhanced_dta_8gb")
        print("pip install " + " ".join(failed_deps))
    else:
        print("✅ All core dependencies installed")
    
    if builtin_failed:
        print(f"❌ Missing built-in modules: {', '.join(builtin_failed)}")
        print("   This indicates a Python installation issue")
    else:
        print("✅ All built-in modules available")
    
    if not cuda_ok:
        print("⚠️  CUDA not available - GPU training disabled")
    
    # Overall status
    if python_ok and not failed_deps and not builtin_failed and cuda_ok:
        print("\n🎉 Environment ready for Enhanced DTA Project!")
        return 0
    elif python_ok and not failed_deps and not builtin_failed:
        print("\n⚠️  Environment ready but CUDA not available (CPU only)")
        return 0
    else:
        print("\n❌ Environment setup incomplete")
        return 1

if __name__ == "__main__":
    sys.exit(main())