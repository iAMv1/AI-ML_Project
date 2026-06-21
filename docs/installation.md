# Installation Guide

## Prerequisites

- Python 3.11+
- Git
- Conda/Miniconda (recommended)
- CUDA 11.8+ (optional, for GPU acceleration)

## Recommended setup

```bash
# 1) Clone and enter repository
git clone <repository-url>
cd AI-ML_Project

# 2) Create environment
conda env create -f environment.yml
conda activate enhanced_dta_8gb

# 3) Install Python package requirements
pip install -r requirements.txt

# 4) Verify dependency health
python scripts/check_dependencies.py
```

## Optional helpers

```bash
# Auto-install missing packages
python scripts/install_missing_deps.py
```

## Verify core imports

```bash
python test_imports.py
```

## Troubleshooting

- **`pytest` or `flake8` not found**: install dependencies from `requirements.txt`.
- **CUDA unavailable**: install CUDA-enabled PyTorch wheels matching your CUDA toolkit.
- **DeepSpeed build issues**: treat DeepSpeed as optional unless required for your experiment.
