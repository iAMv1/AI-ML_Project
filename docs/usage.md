# Usage Guide

## Quick Start

### 1. Data Preparation

Download and preprocess BindingDB data:

```bash
# Download raw data
python scripts/download_data.py

# Preprocess for training
python scripts/preprocess_data.py
```

### 2. Model Training

Train different model architectures:

```bash
# ESM2 with LoRA
python scripts/train_esm2_lora.py

# ESM2 with QLoRA (memory efficient)
python scripts/train_esm2_qlora.py

# Enhanced DoubleSG-DTA
python scripts/train_doublesg.py

# Ensemble model
python scripts/train_ensemble.py
```

### 3. Model Evaluation

```bash
python scripts/evaluate_models.py --model-path checkpoints/esm2_lora/best_model.pt
```

### 4. Inference

```bash
python scripts/run_inference.py --model-path checkpoints/esm2_lora/best_model.pt --input data.csv
```

## Detailed Usage

### Configuration

Models are configured using YAML files in the `config/` directory:

- `model_configs.yaml`: Model architecture settings
- `training_configs.yaml`: Training hyperparameters
- `deepspeed_config.json`: DeepSpeed optimization settings

### Custom Training

```python
from src.data.dataset import create_dataloaders
from src.models.esm2_lora import ESM2LoRAModel
from src.training.trainer import DTATrainer

# Load data
dataloaders = create_dataloaders("data/processed")

# Create model
model = ESM2LoRAModel(config)

# Train
trainer = DTATrainer(model, dataloaders, config)
trainer.train()
```

### Custom Inference

```python
from src.inference.predictor import DTAPredictor

# Load trained model
predictor = DTAPredictor("checkpoints/model.pt")

# Make predictions
protein_seq = "MKWVTFISLLLLFSSAYS..."
smiles = "CCO"
affinity = predictor.predict(protein_seq, smiles)
```

### Batch Processing

```python
# Process multiple protein-drug pairs
pairs = [
    ("PROTEIN1", "SMILES1"),
    ("PROTEIN2", "SMILES2"),
    # ...
]

affinities = predictor.predict_batch(pairs)
```

## Advanced Features

### Memory-Efficient Training

For large models or limited GPU memory:

```bash
# Use gradient checkpointing
python scripts/train_esm2_lora.py --gradient-checkpointing

# Use DeepSpeed ZeRO
python scripts/train_esm2_lora.py --deepspeed config/deepspeed_config.json

# Use QLoRA for 4-bit quantization
python scripts/train_esm2_qlora.py
```

### Hyperparameter Tuning

```python
from src.training.trainer import DTATrainer
import wandb

# Initialize wandb
wandb.init(project="enhanced-dta")

# Sweep configuration
sweep_config = {
    'method': 'bayes',
    'parameters': {
        'learning_rate': {'min': 1e-5, 'max': 1e-3},
        'batch_size': {'values': [16, 32, 64]},
        'lora_r': {'values': [8, 16, 32, 64]}
    }
}

# Run sweep
wandb.sweep(sweep_config, function=train_function)
```

### Model Ensemble

```python
from src.models.ensemble import EnsembleModel

# Create ensemble
models = [
    "checkpoints/esm2_lora/best_model.pt",
    "checkpoints/esm2_qlora/best_model.pt", 
    "checkpoints/doublesg/best_model.pt"
]

ensemble = EnsembleModel(models, weights=[0.4, 0.3, 0.3])
prediction = ensemble.predict(protein_seq, smiles)
```

### Cross-Validation

```python
from sklearn.model_selection import KFold
from src.training.trainer import DTATrainer

kfold = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
    # Create fold-specific dataloaders
    train_loader = create_fold_dataloader(dataset, train_idx)
    val_loader = create_fold_dataloader(dataset, val_idx)
    
    # Train model
    model = ESM2LoRAModel(config)
    trainer = DTATrainer(model, {"train": train_loader, "val": val_loader}, config)
    metrics = trainer.train()
    
    cv_scores.append(metrics['val_pearson'])

print(f"CV Score: {np.mean(cv_scores):.3f} ± {np.std(cv_scores):.3f}")
```

## Data Formats

### Input Data Format

CSV file with columns:
- `protein_sequence`: Amino acid sequence
- `smiles`: SMILES string of the compound
- `affinity_nm`: Binding affinity in nM

### Prediction Output

```json
{
    "protein_sequence": "MKWVT...",
    "smiles": "CCO",
    "predicted_affinity": 123.45,
    "confidence": 0.85,
    "model_used": "esm2_lora"
}
```

## Performance Optimization

### GPU Optimization

```python
# Enable mixed precision
trainer = DTATrainer(model, dataloaders, config, use_amp=True)

# Optimize batch size
trainer.find_optimal_batch_size()

# Use gradient accumulation
config['gradient_accumulation_steps'] = 4
```

### CPU Optimization

```python
# Increase dataloader workers
dataloaders = create_dataloaders(
    "data/processed", 
    num_workers=8,
    pin_memory=True
)

# Use optimized molecular processing
from src.utils.molecular import MolecularProcessor
processor = MolecularProcessor(use_cache=True)
```

## Monitoring and Logging

### Weights & Biases Integration

```python
import wandb

wandb.init(
    project="enhanced-dta",
    config=training_config,
    tags=["esm2", "lora"]
)

# Log metrics during training
wandb.log({"train_loss": loss, "val_pearson": pearson})
```

### TensorBoard Logging

```bash
# Start TensorBoard
tensorboard --logdir logs/tensorboard

# View at http://localhost:6006
```

## Troubleshooting

### Common Issues

1. **Out of memory errors**:
   - Reduce batch size
   - Enable gradient checkpointing
   - Use gradient accumulation

2. **Slow training**:
   - Increase dataloader workers
   - Use mixed precision training
   - Enable compilation (PyTorch 2.0+)

3. **Poor convergence**:
   - Adjust learning rate
   - Use learning rate scheduling
   - Check data preprocessing

### Debug Mode

```bash
# Enable debug logging
python scripts/train_esm2_lora.py --log-level DEBUG

# Profile memory usage
python scripts/train_esm2_lora.py --profile-memory

# Validate data loading
python scripts/train_esm2_lora.py --validate-data-only
```