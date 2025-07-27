#!/usr/bin/env python3
"""
Install missing dependencies for Enhanced DTA Project
Automatically installs any missing libraries detected by the dependency checker
"""

import sys
import subprocess
import importlib
from typing import List

def check_library(import_name: str) -> bool:
    """Check if a library can be imported"""
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        return False

def install_package(package_name: str, use_conda: bool = False) -> bool:
    """Install a package using pip or conda"""
    try:
        if use_conda:
            cmd = ["conda", "install", "-y", package_name]
        else:
            cmd = ["pip", "install", package_name]
        
        print(f"Installing {package_name}...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"✅ Successfully installed {package_name}")
            return True
        else:
            print(f"❌ Failed to install {package_name}: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Error installing {package_name}: {e}")
        return False

def main():
    """Main installation function"""
    print("=" * 60)
    print("Enhanced DTA Project - Missing Dependencies Installer")
    print("=" * 60)
    
    # Dependencies mapping: (pip_name, import_name, conda_name)
    dependencies = [
        ("torch>=2.1.0", "torch", "pytorch"),
        ("torchvision>=0.16.0", "torchvision", "torchvision"),
        ("torchaudio>=2.1.0", "torchaudio", "torchaudio"),
        ("transformers>=4.42.0", "transformers", None),
        ("peft>=0.10.0", "peft", None),
        ("accelerate>=0.24.0", "accelerate", None),
        ("bitsandbytes>=0.43.1", "bitsandbytes", None),
        ("deepspeed>=0.14.0", "deepspeed", None),
        ("torch-geometric>=2.4.0", "torch_geometric", None),
        ("rdkit-pypi>=2022.9.5", "rdkit", "rdkit"),
        ("numpy>=1.24.0", "numpy", "numpy"),
        ("pandas>=2.0.0", "pandas", "pandas"),
        ("scipy>=1.10.0", "scipy", "scipy"),
        ("scikit-learn>=1.3.0", "sklearn", "scikit-learn"),
        ("matplotlib>=3.7.0", "matplotlib", "matplotlib"),
        ("seaborn>=0.12.0", "seaborn", "seaborn"),
        ("plotly>=5.15.0", "plotly", None),
        ("tensorboard>=2.14.0", "tensorboard", None),
        ("wandb>=0.15.0", "wandb", None),
        ("tqdm>=4.65.0", "tqdm", "tqdm"),
        ("pyyaml>=6.0", "yaml", "pyyaml"),
        ("requests>=2.31.0", "requests", "requests"),
        ("biotite>=0.39.0", "biotite", None),
        ("psutil>=5.9.0", "psutil", "psutil"),
        ("py3Dmol>=2.0.0", "py3Dmol", None),
        ("pytest>=7.4.0", "pytest", "pytest"),
        ("datasets>=2.14.0", "datasets", None),
        ("tokenizers>=0.15.0", "tokenizers", None),
        ("torchensemble>=0.1.3", "torchensemble", None),
        ("black>=23.7.0", "black", None),
        ("flake8>=6.0.0", "flake8", None),
        ("jupyter>=1.0.0", "jupyter", "jupyter"),
    ]
    
    missing_packages = []
    
    # Check which packages are missing
    print("Checking installed packages...")
    for pip_name, import_name, conda_name in dependencies:
        if not check_library(import_name):
            missing_packages.append((pip_name, import_name, conda_name))
            print(f"❌ Missing: {import_name}")
        else:
            print(f"✅ Found: {import_name}")
    
    if not missing_packages:
        print("\n🎉 All dependencies are already installed!")
        return 0
    
    print(f"\nFound {len(missing_packages)} missing packages")
    
    # Ask user for installation method
    print("\nChoose installation method:")
    print("1. pip (recommended)")
    print("2. conda (for some packages)")
    print("3. mixed (conda for available packages, pip for others)")
    
    choice = input("Enter choice (1-3): ").strip()
    
    failed_installs = []
    
    for pip_name, import_name, conda_name in missing_packages:
        success = False
        
        if choice == "2" and conda_name:
            # Try conda first
            success = install_package(conda_name, use_conda=True)
        elif choice == "3":
            # Try conda first if available, then pip
            if conda_name:
                success = install_package(conda_name, use_conda=True)
            if not success:
                success = install_package(pip_name, use_conda=False)
        else:
            # Use pip
            success = install_package(pip_name, use_conda=False)
        
        if not success:
            failed_installs.append(import_name)
    
    # Summary
    print("\n" + "=" * 60)
    print("Installation Summary")
    print("=" * 60)
    
    if failed_installs:
        print(f"❌ Failed to install: {', '.join(failed_installs)}")
        print("\nManual installation commands:")
        for pip_name, import_name, conda_name in missing_packages:
            if import_name in failed_installs:
                print(f"pip install {pip_name}")
        return 1
    else:
        print("✅ All missing dependencies installed successfully!")
        print("\nRun 'python scripts/check_dependencies.py' to verify installation")
        return 0

if __name__ == "__main__":
    sys.exit(main())