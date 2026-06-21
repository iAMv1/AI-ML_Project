# API Reference

This reference summarizes key modules and script entry points.

## Package modules

### `src.data`

- `dataset.py`: dataset loading and dataloader creation
- `preprocessor.py`: preprocessing pipeline for raw BindingDB-style data
- `download_bindingdb.py`: data retrieval helpers

### `src.models`

- `esm2_lora.py`: ESM2 model with LoRA adapters
- `esm2_qlora.py`: quantized ESM2 variant for lower memory use
- `doublesg_enhanced.py`: enhanced DoubleSG architecture
- `ensemble.py`: combining predictions from multiple models

### `src.training`

- `trainer.py`: training loop orchestration
- `metrics.py`: core metric calculations
- `memory_efficient.py`: memory optimization helpers

### `src.inference`

- `predictor.py`: single-model prediction interface
- `ensemble_predictor.py`: ensemble inference interface

### `src.generation`

- `drug_generator.py`, `gan_generator.py`, `molecular_vae.py`: molecule generation workflows

## Script entry points (`scripts/`)

- `download_data.py`: download raw datasets
- `preprocess_data.py`: prepare model-ready datasets
- `train_esm2_lora.py`, `train_esm2_qlora.py`, `train_doublesg.py`, `train_ensemble.py`: training flows
- `evaluate_models.py`: evaluation and reporting
- `run_inference.py`: prediction CLI
- `benchmark_models.py`: benchmark and comparison suite
- `check_dependencies.py` / `install_missing_deps.py`: environment validation and remediation
