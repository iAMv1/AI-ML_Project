# Drug-Target Affinity (DTA) Prediction

A clean, efficient framework for drug-target affinity prediction using protein language models and memory-efficient training.

## Features

- **Multiple Model Architectures**: ESM2 with LoRA/QLoRA, Enhanced DoubleSG-DTA, ensemble methods
- **Memory-Efficient Training**: Gradient checkpointing and quantization support
- **Complete Data Pipeline**: BindingDB integration with preprocessing
- **Production Ready**: Inference API and comprehensive evaluation metrics

## Quick Start

```bash
# 1. Setup environment
bash scripts/setup_environment.sh

# 2. Check system and dependencies
python scripts/check_system.py

# 3. Download and preprocess data
python scripts/download_data.py
python scripts/preprocess_data.py

# 4. Train models
python scripts/train_esm2_lora.py    # ESM2 with LoRA
python scripts/train_esm2_qlora.py   # ESM2 with QLoRA
python scripts/train_doublesg.py     # Enhanced DoubleSG-DTA

# 5. Evaluate and run inference
python scripts/evaluate_models.py
python scripts/run_inference.py
```

## Project Structure

```
├── src/                    # Source code
│   ├── data/              # Data processing modules
│   ├── models/            # Model implementations
│   ├── training/          # Training utilities
│   ├── inference/         # Inference modules
│   └── utils/             # Utility functions
├── scripts/               # Executable scripts
├── tests/                 # Unit tests
├── notebooks/             # Jupyter notebooks
├── docs/                  # Documentation
├── config/                # Configuration files
└── data/                  # Data directories
```

## Requirements

- Python 3.11+
- PyTorch 2.1+, Transformers 4.42+, PEFT 0.10+
- RDKit, Biotite (molecular/protein processing)
- CUDA 11.8+ (for GPU support)

Download BindingDB data: [BindingDB_All_2D_202507_sdf.zip](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/SDFdownload.jsp?download_file=/rwd/bind/downloads/BindingDB_All_2D_202507_sdf.zip)

## Documentation

- [Installation Guide](docs/installation.md)
- [Usage Instructions](docs/usage.md)
- [Model Details](docs/model_details.md)
- [API Reference](docs/api_reference.md)

## License

MIT License