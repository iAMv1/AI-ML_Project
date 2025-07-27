# Installation Guide

## Prerequisites

- Python 3.11 or higher
- CUDA 11.8+ (for GPU support)
- Git
- Conda or Miniconda

## Quick Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd enhanced_dta_project
   ```

2. **Run the setup script**:
   ```bash
   bash scripts/setup_environment.sh
   ```

3. **Activate the environment**:
   ```bash
   conda activate enhanced_dta_8gb
   ```

4. **Check dependencies**:
   ```bash
   python scripts/check_dependencies.py
   ```

5. **Install missing dependencies (if any)**:
   ```bash
   python scripts/install_missing_deps.py
   ```

## Manual Installation

### 1. Create Conda Environment

```bash
conda env create -f environment.yml
conda activate enhanced_dta_8gb
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install RDKit (for molecular processing)

```bash
conda install -c conda-forge rdkit
```

### 4. Install PyTorch with CUDA support

```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CPU only
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 5. Install Additional Dependencies

```bash
# For LoRA/QLoRA support
pip install peft bitsandbytes

# For DeepSpeed (optional)
pip install deepspeed

# For ESM2 models
pip install fair-esm
```

## Verification

Test your installation:

```bash
python -c "
import torch
import transformers
import rdkit
from peft import LoraConfig
print('All dependencies installed successfully!')
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
"
```

## Troubleshooting

### Common Issues

1. **CUDA not available**:
   - Ensure NVIDIA drivers are installed
   - Install CUDA toolkit matching your PyTorch version

2. **RDKit import error**:
   ```bash
   conda install -c conda-forge rdkit
   ```

3. **DeepSpeed compilation issues**:
   ```bash
   # Install with pre-compiled wheels
   pip install deepspeed --no-build-isolation
   ```

4. **Memory issues during installation**:
   ```bash
   # Install with limited parallelism
   pip install --no-cache-dir -r requirements.txt
   ```

### GPU Setup

For optimal performance with large models:

1. **Check GPU memory**:
   ```bash
   nvidia-smi
   ```

2. **Set memory fraction** (if needed):
   ```python
   import torch
   torch.cuda.set_per_process_memory_fraction(0.8)
   ```

3. **Enable mixed precision**:
   - Ensure your GPU supports FP16 (RTX series, V100, A100, etc.)

## Development Setup

For development and testing:

```bash
# Install development dependencies
pip install pytest black flake8 mypy

# Set up pre-commit hooks
pip install pre-commit
pre-commit install
```

## Docker Installation (Alternative)

```dockerfile
FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-devel

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN pip install -e .
```

Build and run:
```bash
docker build -t enhanced-dta .
docker run --gpus all -it enhanced-dta
```
##
 Dependency Management Tools

### Check Dependencies
```bash
python scripts/check_dependencies.py
```
This script will:
- Verify Python 3.11+ is installed
- Check all required libraries are available
- Test CUDA availability and GPU memory
- Provide a summary of missing dependencies

### Install Missing Dependencies
```bash
python scripts/install_missing_deps.py
```
This script will:
- Automatically detect missing libraries
- Offer installation options (pip, conda, or mixed)
- Install missing packages automatically
- Provide manual installation commands for failed packages

## Troubleshooting

### Common Issues

1. **Python Version Error**
   ```
   Python 3.11+ required
   ```
   **Solution**: Update to Python 3.11 or higher using conda:
   ```bash
   conda install python=3.11
   ```

2. **CUDA Not Available**
   ```
   CUDA: Not available
   ```
   **Solution**: Install CUDA toolkit and compatible PyTorch:
   ```bash
   # Install CUDA-enabled PyTorch
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

3. **Memory Issues**
   ```
   CUDA out of memory
   ```
   **Solution**: The project is optimized for 8GB VRAM. If you have less:
   - Reduce batch size in config files
   - Enable gradient checkpointing
   - Use QLoRA instead of LoRA

4. **RDKit Installation Issues**
   ```
   ImportError: No module named 'rdkit'
   ```
   **Solution**: Install RDKit via conda (recommended):
   ```bash
   conda install -c conda-forge rdkit
   ```

5. **DeepSpeed Installation Issues**
   ```
   DeepSpeed installation failed
   ```
   **Solution**: Install build tools and try again:
   ```bash
   # Windows
   pip install deepspeed --global-option="build_ext" --global-option="-j8"
   
   # Linux
   DS_BUILD_CPU_ADAM=1 pip install deepspeed
   ```

### Environment Verification

After installation, verify your environment:

```bash
# Activate environment
conda activate enhanced_dta_8gb

# Check all dependencies
python scripts/check_dependencies.py

# Test basic imports
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import rdkit; print('RDKit: OK')"
```

### Performance Optimization

For optimal performance on 8GB VRAM:

1. **Enable mixed precision training**:
   ```yaml
   # In training config
   mixed_precision: true
   fp16: true
   ```

2. **Use gradient checkpointing**:
   ```yaml
   # In model config
   gradient_checkpointing: true
   ```

3. **Optimize batch sizes**:
   ```yaml
   # Start with small batch sizes
   batch_size: 4
   gradient_accumulation_steps: 4
   ```

## Getting Help

If you encounter issues not covered here:

1. Check the [GitHub Issues](https://github.com/your-repo/enhanced_dta_project/issues)
2. Run the dependency checker for detailed diagnostics
3. Check CUDA compatibility with your GPU
4. Verify you have sufficient disk space (>10GB recommended)