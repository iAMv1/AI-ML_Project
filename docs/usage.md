# Usage Guide

## End-to-end workflow

## 1. Download data

```bash
python scripts/download_data.py
```

## 2. Preprocess data

```bash
python scripts/preprocess_data.py
```

## 3. Train model variants

```bash
python scripts/train_esm2_lora.py
python scripts/train_esm2_qlora.py
python scripts/train_doublesg.py
python scripts/train_ensemble.py
```

## 4. Evaluate

```bash
python scripts/evaluate_models.py
```

## 5. Run inference

```bash
python scripts/run_inference.py
```

## 6. Benchmark

```bash
python scripts/benchmark_models.py
```

## Useful test commands

```bash
python -m pytest -q
python test_project.py
```

## Notes

- Configuration files are in `config/`.
- Outputs (models/logs/results) should be organized by experiment name.
- Prefer QLoRA when GPU memory is constrained.
