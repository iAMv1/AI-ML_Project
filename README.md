# Enhanced Drug-Target Affinity (DTA) Prediction Project

A comprehensive framework for drug-target affinity prediction using state-of-the-art protein language models and memory-efficient training techniques.

## Features

- **Multiple Model Architectures**: ESM2 with LoRA/QLoRA, Enhanced DoubleSG-DTA, and ensemble methods
- **Memory-Efficient Training**: DeepSpeed integration and gradient checkpointing
- **Comprehensive Data Pipeline**: BindingDB integration with preprocessing and caching
- **Robust Evaluation**: Multiple metrics and cross-validation support
- **Production Ready**: Inference API and model serving capabilities

## Quick Start

1. **Setup Environment**:
   ```bash
   bash scripts/setup_environment.sh
   ```

2. **Download and Preprocess Data**:
   ```bash
   python scripts/download_data.py
   python scripts/preprocess_data.py
   ```

3. **Train Models**:
   ```bash
   # ESM2 with LoRA
   python scripts/train_esm2_lora.py
   
   # ESM2 with QLoRA
   python scripts/train_esm2_qlora.py
   
   # Enhanced DoubleSG-DTA
   python scripts/train_doublesg.py
   ```

4. **Evaluate and Run Inference**:
   ```bash
   python scripts/evaluate_models.py
   python scripts/run_inference.py
   ```

## Project Structure

See the detailed project structure in the repository for information about each component.

## Documentation

- [Installation Guide](docs/installation.md)
- [Usage Instructions](docs/usage.md)
- [Model Details](docs/model_details.md)
- [API Reference](docs/api_reference.md)

## Requirements

- Python 3.11+
- PyTorch 2.1+
- Transformers 4.42+
- DeepSpeed 0.14+
- PEFT 0.10+ (for LoRA/QLoRA)
- RDKit
- Biotite
- CUDA 11.8+ (for GPU support)
- Download BindingDB data -[text](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/SDFdownload.jsp?download_file=/rwd/bind/downloads/BindingDB_All_2D_202507_sdf.zip)

## License

MIT License - see LICENSE file for details.