#!/usr/bin/env python3
"""Comprehensive system and dependency check"""

import sys
import os
import subprocess
from pathlib import Path

def check_python_version():
    """Check Python version"""
    print("=== Python Version Check ===")
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor == 11:
        print("[OK] Python 3.11 detected")
        return True
    else:
        print(f"[WARNING] Expected Python 3.11, got {version.major}.{version.minor}")
        return False

def check_dependencies():
    """Check all required dependencies"""
    print("\n=== Dependency Check ===")
    
    required_packages = {
        'torch': '2.1.0',
        'transformers': '4.42.0',
        'peft': '0.10.0',
        'pandas': '2.0.0',
        'numpy': '1.24.0',
        'rdkit': '2022.9.5',
        'scikit-learn': '1.3.0',
        'matplotlib': '3.7.0',
        'seaborn': '0.12.0',
        'tqdm': '4.65.0',
        'pyyaml': '6.0',
        'requests': '2.31.0'
    }
    
    all_good = True
    
    for package, min_version in required_packages.items():
        try:
            if package == 'rdkit':
                import rdkit
                from rdkit import Chem
                print(f"[OK] {package} - RDKit imported successfully")
            elif package == 'torch':
                import torch
                print(f"[OK] {package} {torch.__version__}")
                print(f"    CUDA available: {torch.cuda.is_available()}")
            elif package == 'transformers':
                import transformers
                print(f"[OK] {package} {transformers.__version__}")
            elif package == 'peft':
                import peft
                print(f"[OK] {package} {peft.__version__}")
            elif package == 'pandas':
                import pandas as pd
                print(f"[OK] {package} {pd.__version__}")
            elif package == 'numpy':
                import numpy as np
                print(f"[OK] {package} {np.__version__}")
            elif package == 'scikit-learn':
                import sklearn
                print(f"[OK] sklearn {sklearn.__version__}")
            elif package == 'matplotlib':
                import matplotlib
                print(f"[OK] {package} {matplotlib.__version__}")
            elif package == 'seaborn':
                import seaborn as sns
                print(f"[OK] {package} {sns.__version__}")
            elif package == 'tqdm':
                import tqdm
                print(f"[OK] {package} {tqdm.__version__}")
            elif package == 'pyyaml':
                import yaml
                print(f"[OK] yaml imported successfully")
            elif package == 'requests':
                import requests
                print(f"[OK] {package} {requests.__version__}")
                
        except ImportError as e:
            print(f"[ERROR] {package} not found: {e}")
            all_good = False
        except Exception as e:
            print(f"[WARNING] {package} import issue: {e}")
    
    return all_good

def check_file_syntax():
    """Check syntax of key Python files"""
    print("\n=== Syntax Check ===")
    
    key_files = [
        'enhanced_dta_project/scripts/preprocess_data.py',
        'enhanced_dta_project/src/data/download_bindingdb.py',
        'enhanced_dta_project/src/data/preprocessor.py',
        'enhanced_dta_project/src/data/dataset.py',
        'enhanced_dta_project/src/models/esm2_lora.py',
        'enhanced_dta_project/src/training/trainer.py'
    ]
    
    all_good = True
    
    for file_path in key_files:
        if os.path.exists(file_path):
            try:
                result = subprocess.run([
                    sys.executable, '-m', 'py_compile', file_path
                ], capture_output=True, text=True, timeout=30)
                
                if result.returncode == 0:
                    print(f"[OK] {file_path}")
                else:
                    print(f"[ERROR] {file_path}: {result.stderr}")
                    all_good = False
                    
            except subprocess.TimeoutExpired:
                print(f"[ERROR] {file_path}: Compilation timeout")
                all_good = False
            except Exception as e:
                print(f"[ERROR] {file_path}: {e}")
                all_good = False
        else:
            print(f"[WARNING] {file_path}: File not found")
    
    return all_good

def check_data_files():
    """Check if data files exist"""
    print("\n=== Data Files Check ===")
    
    data_files = [
        'enhanced_dta_project/data/processed/bindingdb_processed.csv',
        'enhanced_dta_project/data/raw/test_sample.tsv'
    ]
    
    for file_path in data_files:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            print(f"[OK] {file_path} ({size} bytes)")
        else:
            print(f"[INFO] {file_path}: Not found (will be created when needed)")

def check_directories():
    """Check if required directories exist"""
    print("\n=== Directory Structure Check ===")
    
    required_dirs = [
        'enhanced_dta_project/src',
        'enhanced_dta_project/data/raw',
        'enhanced_dta_project/data/processed',
        'enhanced_dta_project/data/cache',
        'enhanced_dta_project/logs',
        'enhanced_dta_project/checkpoints',
        'enhanced_dta_project/config'
    ]
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"[OK] {dir_path}")
        else:
            print(f"[INFO] Creating {dir_path}")
            os.makedirs(dir_path, exist_ok=True)

def main():
    """Run all checks"""
    print("Enhanced DTA Project - System Check")
    print("=" * 50)
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("File Syntax", check_file_syntax),
        ("Data Files", check_data_files),
        ("Directories", check_directories)
    ]
    
    all_passed = True
    
    for check_name, check_func in checks:
        try:
            result = check_func()
            if result is False:
                all_passed = False
        except Exception as e:
            print(f"[ERROR] {check_name} check failed: {e}")
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("[SUCCESS] All checks passed! System is ready.")
    else:
        print("[WARNING] Some checks failed. Please review the output above.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)