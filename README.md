# AI-ML Project: Drug–Target Affinity Prediction

A research and engineering repository for drug–target affinity (DTA) prediction using protein language models, graph-based molecular features, and memory-efficient training workflows.

## What this repository includes

- End-to-end DTA pipeline (download, preprocess, train, evaluate, infer)
- Multiple model options (ESM2 LoRA/QLoRA, DoubleSG variants, ensemble)
- Script-based workflows for experimentation and benchmarking
- Config-driven setup in `config/`
- Centralized documentation in `/docs`

## Quick start

1. Set up environment
   ```bash
   bash scripts/setup_environment.sh
   ```
2. Download and preprocess data
   ```bash
   python scripts/download_data.py
   python scripts/preprocess_data.py
   ```
3. Train a model
   ```bash
   python scripts/train_esm2_lora.py
   ```
4. Evaluate and run inference
   ```bash
   python scripts/evaluate_models.py
   python scripts/run_inference.py
   ```

## Documentation

All project documents are maintained in the `docs/` folder:

- [Documentation Index](docs/README.md)
- [Installation Guide](docs/installation.md)
- [Usage Guide](docs/usage.md)
- [API Reference](docs/api_reference.md)
- [Model Details](docs/model_details.md)
- [Repository Structure](docs/repository_structure.md)
- [Contributing Guide](docs/contributing.md)
- [Future Roadmap](docs/future_roadmap.md)

## Primary folders

- `src/` – core implementation
- `scripts/` – runnable workflows
- `config/` – model/training/generation configuration
- `tests/` – automated tests
- `data/` – raw/processed/test data layout
- `docs/` – all repository documentation

## Requirements

- Python 3.11+
- PyTorch 2.1+
- Transformers 4.42+
- Optional CUDA 11.8+ for GPU workflows

## License

MIT (see `LICENSE` if available in your branch).
