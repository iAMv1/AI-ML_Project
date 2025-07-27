#!/usr/bin/env python3
"""Quick installer for missing dependencies"""

import subprocess
import sys

def install_package(package):
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ Failed to install {package}")
        return False

def main():
    print("Installing missing dependencies for Enhanced DTA Project...")
    
    # Critical dependencies
    critical_deps = [
        "peft>=0.10.0",
        "accelerate>=0.24.0", 
        "datasets>=2.14.0",
        "tokenizers>=0.15.0",
        "biotite>=0.39.0"
    ]
    
    # Training dependencies
    training_deps = [
        "bitsandbytes>=0.43.1",
        "deepspeed>=0.14.0",
        "tensorboard>=2.14.0",
        "wandb>=0.15.0"
    ]
    
    # Optional dependencies
    optional_deps = [
        "py3Dmol>=2.0.0",
        "torchensemble>=0.1.3",
        "black>=23.7.0",
        "flake8>=6.0.0"
    ]
    
    print("\n1. Installing critical dependencies...")
    for dep in critical_deps:
        install_package(dep)
    
    print("\n2. Installing training dependencies...")
    for dep in training_deps:
        install_package(dep)
    
    print("\n3. Installing optional dependencies...")
    for dep in optional_deps:
        install_package(dep)
    
    print("\n✅ Installation complete!")
    print("Run 'python scripts/check_dependencies.py' to verify installation")

if __name__ == "__main__":
    main()