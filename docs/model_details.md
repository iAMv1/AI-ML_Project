# Model Details
# Model Details

## ESM2-QLoRA
- Transformer-based protein encoder
- QLoRA enables 4-bit quantized fine-tuning
- Good for memory-limited GPUs

## ESM2-LoRA
- Standard LoRA (no quantization)
- Higher accuracy but higher memory usage

## DoubleSG-Enhanced
- Enhanced Drug GNN + Protein CNN/Attention
- Specialized for DTA regression

## Ensemble
- Memory-efficient weighted or meta-stacked ensemble of above three
