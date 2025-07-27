#!/bin/bash

# Enhanced DTA Project - Environment Setup Script for 8GB VRAM
# This script sets up the complete development environment

set -e  # Exit on any error

echo "=========================================="
echo "Enhanced DTA Project Environment Setup"
echo "=========================================="

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

# Check system requirements
check_requirements() {
    print_step "Checking system requirements..."
    
    # Check GPU
    if command -v nvidia-smi &> /dev/null; then
        GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
        print_status "GPU detected with ${GPU_MEM} MB VRAM"
        
        if [ "$GPU_MEM" -lt 7000 ]; then
            print_warning "GPU memory is less than 8GB. Some configurations may need adjustment."
        fi
    else
        print_error "NVIDIA GPU not detected. This project requires CUDA-capable GPU."
        exit 1
    fi
    
    # Check system memory
    TOTAL_MEM=$(free -g | awk '/^Mem:/{print $2}')
    print_status "System memory: ${TOTAL_MEM} GB"
    
    if [ "$TOTAL_MEM" -lt 16 ]; then
        print_warning "System memory is less than 32GB. CPU offloading may be limited."
    fi
    
    # Check disk space
    AVAILABLE_SPACE=$(df -BG . | awk 'NR==2 {print $4}' | sed 's/G//')
    print_status "Available disk space: ${AVAILABLE_SPACE} GB"
    
    if [ "$AVAILABLE_SPACE" -lt 100 ]; then
        print_error "Insufficient disk space. Need at least 100GB free."
        exit 1
    fi
}

# Setup conda environment
setup_conda_env() {
    print_step "Setting up conda environment..."
    
    # Check if conda is installed
    if ! command -v conda &> /dev/null; then
        print_error "Conda not found. Please install Miniconda or Anaconda first."
        print_status "Download from: https://docs.conda.io/en/latest/miniconda.html"
        exit 1
    fi
    
    # Create environment
    ENV_NAME="enhanced_dta_8gb"
    
    if conda env list | grep -q "$ENV_NAME"; then
        print_warning "Environment $ENV_NAME already exists. Removing..."
        conda env remove -n "$ENV_NAME" -y
    fi
    
    print_status "Creating conda environment: $ENV_NAME"
    conda env create -f environment.yml
    
    print_status "Conda environment created successfully!"
}

# Install additional dependencies
install_dependencies() {
    print_step "Installing additional dependencies..."
    
    # Activate environment
    source $(conda info --base)/etc/profile.d/conda.sh
    conda activate enhanced_dta_8gb
    
    # Install PyTorch with CUDA support
    print_status "Installing PyTorch with CUDA 11.8..."
    pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
    
    # Install additional packages
    print_status "Installing additional packages..."
    pip install -r requirements.txt
    
    # Install project in development mode
    print_status "Installing project in development mode..."
    pip install -e .
    
    print_status "Dependencies installed successfully!"
}

# Setup project directories
setup_directories() {
    print_step "Setting up project directories..."
    
    # Create all necessary directories
    mkdir -p data/{raw,processed,splits,cache}
    mkdir -p checkpoints/{esm2_lora,esm2_qlora,doublesg_enhanced,ensemble}
    mkdir -p logs/{tensorboard,training_logs}
    mkdir -p results/{metrics,predictions,figures}
    mkdir -p tests
    
    # Create __init__.py files
    touch src/__init__.py
    touch src/data/__init__.py
    touch src/models/__init__.py
    touch src/training/__init__.py
    touch src/utils/__init__.py
    touch src/inference/__init__.py
    touch tests/__init__.py
    
    print_status "Project directories created successfully!"
}

# Setup memory optimization
setup_memory_optimization() {
    print_step "Setting up memory optimization..."
    
    # Create memory optimization script
    cat > scripts/set_memory_env.sh << 'EOF'
#!/bin/bash
# Memory optimization environment variables for 8GB VRAM

export CUDA_LAUNCH_BLOCKING=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# DeepSpeed environment variables
export MASTER_ADDR=localhost
export MASTER_PORT=12355
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1

echo "Memory optimization environment variables set!"
EOF
    
    chmod +x scripts/set_memory_env.sh
    
    print_status "Memory optimization setup complete!"
}

# Test installation
test_installation() {
    print_step "Testing installation..."
    
    # Activate environment
    source $(conda info --base)/etc/profile.d/conda.sh
    conda activate enhanced_dta_8gb
    
    # Test PyTorch CUDA
    python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU name: {torch.cuda.get_device_name(0)}')
    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"
    
    # Test key imports
    python -c "
try:
    import transformers
    import peft
    import bitsandbytes
    import deepspeed
    import torch_geometric
    import rdkit
    import torchensemble
    print('All key packages imported successfully!')
except ImportError as e:
    print(f'Import error: {e}')
    exit(1)
"
    
    print_status "Installation test completed successfully!"
}

# Main execution
main() {
    print_status "Starting Enhanced DTA Project setup..."
    
    check_requirements
    setup_conda_env
    install_dependencies
    setup_directories
    setup_memory_optimization
    test_installation
    
    echo
    echo "=========================================="
    print_status "Setup completed successfully!"
    echo "=========================================="
    echo
    print_status "Next steps:"
    echo "1. Activate environment: conda activate enhanced_dta_8gb"
    echo "2. Set memory optimization: source scripts/set_memory_env.sh"
    echo "3. Download data: python scripts/download_data.py"
    echo "4. Start training: python scripts/train_esm2_qlora.py"
    echo
    print_status "For more information, see README.md"
}

# Run main function
main "$@"
