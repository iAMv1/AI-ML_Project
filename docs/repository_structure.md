# Repository Structure

```text
AI-ML_Project/
├── config/        # YAML/JSON experiment and runtime configuration
├── data/          # Raw, processed, and test data artifacts
├── docs/          # All documentation for this repository
├── notebooks/     # Exploration and analysis notebooks
├── scripts/       # Command-line workflows for data, training, evaluation, inference
├── src/           # Python source code by domain module
│   ├── benchmarking/
│   ├── data/
│   ├── generation/
│   ├── inference/
│   ├── models/
│   ├── training/
│   └── utils/
├── tests/         # Automated unit/integration tests
├── requirements.txt
├── environment.yml
└── README.md
```

## Ownership intent

- `src/`: reusable library code
- `scripts/`: executable orchestration for experiments
- `config/`: reproducibility and centralized parameter control
- `docs/`: single source of truth for repository documentation
