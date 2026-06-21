# Contributing Guide

## Contribution flow

1. Create a feature branch.
2. Make focused changes with clear commit messages.
3. Run tests and checks locally.
4. Update docs when behavior or workflows change.
5. Open a pull request with summary and validation notes.

## Minimum validation

```bash
python -m pytest -q
python test_project.py
```

If available in your environment, run style checks:

```bash
flake8 .
```

## Documentation rule

Any functional change should include corresponding updates in `docs/` and, where relevant, root `README.md`.
