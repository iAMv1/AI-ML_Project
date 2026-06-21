# Future Roadmap

This document captures the next improvements for the repository.

## Near-term priorities

1. **Dependency reliability**
   - Keep `requirements.txt` and `environment.yml` aligned.
   - Add stricter version pinning for critical libraries.

2. **Training reproducibility**
   - Standardize seed handling across all training scripts.
   - Persist full run configs with checkpoints.

3. **Testing quality**
   - Increase coverage in `src/inference`, `src/generation`, and script-level integration paths.
   - Add fast smoke tests for every training entry script.

4. **Documentation depth**
   - Add dataset schema examples.
   - Add per-script argument documentation and expected outputs.

## Mid-term priorities

1. **Experiment tracking standardization**
   - Unify logging and tracking conventions (TensorBoard/W&B metadata schema).

2. **Model packaging**
   - Provide reproducible model export and loading contracts.

3. **Performance and scaling**
   - Extend benchmarking suite to include latency, memory, and throughput baselines.

## Long-term priorities

1. **Deployment readiness**
   - Introduce a lightweight service layer for inference.

2. **Data governance**
   - Add data lineage metadata and quality checks in preprocessing.

3. **Automated CI hardening**
   - Enforce tests/lint/docs checks on every pull request.

## Review cadence

Review and update this roadmap at least once per month or after major model/data pipeline changes.
