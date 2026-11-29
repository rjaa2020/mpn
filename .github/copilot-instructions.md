# Copilot repository instructions

## Scope and architecture

- Work from the repository root and keep changes small and reproducible.
- This is an experimental PyTorch repository organized as the `mpn/` package, with one command-line entry point: `python -m mpn <command>`.
- HPN/FreeNet, MPN, and HebbFF share Hebbian machinery in `mpn/models.py`.
- HebbFF uses additive plasticity, MPN uses multiplicative plasticity, and HPN/FreeNet uses the plastic matrix as the effective weight.
- Prefer shared implementations in `mpn/models.py`, `mpn/net_utils.py`, and `mpn/support.py`; do not duplicate existing model or dataset logic.
- Preserve tensor conventions: batch dimensions precede `(output, input)` plastic matrices, and state must reset/eval/train correctly.
- Preserve existing CLI flags, constructor kwargs, save formats, and defaults unless the request explicitly changes them.

## Editing rules

- Read the implementation and its shared base before changing model or training behavior.
- Keep local naming and formatting; use Ruff formatting and isort conventions configured in `.pre-commit-config.yaml`.
- Use `argparse` for CLI options and `logging` for training/library output. Add runnable commands to `mpn/__main__.py` and keep reusable logic in package modules.
- Make shape assumptions explicit with comments or assertions when adding broadcasts or reshapes.
- Do not perform broad style-only rewrites or unrelated refactors.
- Do not add dependencies or generated artifacts. Ignore plots, checkpoints, logs, data, `run/`, `res/`, `saved_nets/`, and notebooks' checkpoints by repository conventions.
- Update `README.md` for changed entry points or materially changed files. Update architecture/glossary notes when equations or model definitions change.

## Validation

- When adding or materially changing a model, add focused test cases for construction, forward shapes, state reset/isolation, train/eval behavior, backward/loss execution, supported eta/lambda types, and model-specific effective-weight behavior.
- Include save/load round trips and one small seed-based regression when those paths change. Keep tests tiny and CPU-compatible; do not depend on full training or NeuroGym benchmarks.
- Prefer pytest in a `tests/` directory once a test suite is introduced; add only the minimal configuration required to run it.
- First check syntax: `python -m compileall -q mpn tests`.
- Run configured checks when available: `pre-commit run --all-files`.
- Run focused tests with `python -m pytest tests/ -q` after adding or changing model behavior.
- Use the narrowest relevant smoke check. Training entry points support `--help`; comparison and GUI paths can be smoke-tested with one seed or import checks.
- Run focused tests with `python -m pytest tests/ -q` when applicable; do not claim a full test pass when only syntax or smoke checks ran.
- Avoid expensive full training; report missing optional dependencies or unavailable NeuroGym/tasks instead of bypassing them.
