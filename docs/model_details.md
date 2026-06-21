# Model Details

## ESM2 + LoRA

- Uses ESM2 protein representations with low-rank adaptation layers.
- Good baseline when memory is available and stable quality is needed.

## ESM2 + QLoRA

- Quantized fine-tuning path for lower VRAM usage.
- Best fit for constrained hardware and wider experimentation.

## DoubleSG Enhanced

- Specialized DTA model blending molecular and protein features.
- Useful when graph/molecular inductive bias is important.

## Ensemble

- Combines multiple trained models for improved robustness.
- Recommended for final evaluation and deployment candidates.

## Selection guidance

- Start: ESM2 LoRA
- Limited GPU memory: ESM2 QLoRA
- Architecture diversity: DoubleSG Enhanced
- Best final accuracy target: Ensemble
