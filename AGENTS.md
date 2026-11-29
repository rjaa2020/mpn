# Agent Instructions

## Repository purpose

MPN is a Python/PyTorch research repository for feedforward and recurrent plastic neural networks. The main implementations are HebbFF, MPN, and HPN (also called FreeNet). Experiments compare these architectures on delayed decision-making tasks.

Work at the repository root unless a task clearly targets another directory. Keep changes minimal, reproducible, and directly relevant to the requested experiment or implementation.

## File map

- `mpn/models.py`: HPN, HebbFF, and MPN implementations, shared plasticity, and basic constructors.
- `mpn/net_utils.py`: shared network utilities and training helpers.
- `mpn/experiments.py`: context-delay, NeuroGym, and eta-comparison experiment runners.
- `mpn/tasks.py`: custom task generation and trial construction.
- `mpn/analysis.py`: fixed-point and state analysis.
- `mpn/support.py`: dataset conversion, logging, plotting, and experiment helpers.
- `mpn/gui.py`: task explorer and human-facing GUI.
- `mpn/__main__.py`: unified command-line dispatcher (`python -m mpn <command>`).
- `*.md`: architecture, parameter-count, result, and paper/glossary notes.

Read the nearest related implementation and shared base module before editing. Do not duplicate behavior already provided by `mpn/models.py`, `mpn/net_utils.py`, or `mpn/support.py`.

## Architecture invariants

- Preserve the names and meanings of the three model families:
  - HebbFF uses additive plasticity.
  - MPN uses multiplicative plasticity.
  - HPN/FreeNet uses no fixed base weight.
- Keep `A` as the Hebbian state and use the existing update/decay conventions unless the task explicitly changes them.
- Preserve batch dimensions and tensor shapes in plastic operations. Hebbian matrices are commonly `(batch, output, input)`; do not silently transpose or flatten them.
- Retain support for scalar, pre-vector, post-vector, and matrix eta/lambda configurations where applicable.
- Preserve `train`, `eval`, and state-reset behavior. A forward pass or reset must not leak state across batches or experiments unless that is intentionally specified.
- Keep shared interfaces compatible: constructor kwargs, `fit`, `reset_state`, effective-weight methods, save/load helpers, and CLI flags are public to scripts and notebooks.

## Python conventions

- Use Python 3 with PyTorch, NumPy, and Matplotlib conventions already used by the repository.
- Follow `.pre-commit-config.yaml`: Ruff formatting/linting, isort with Black profile, trailing whitespace, YAML checks, and end-of-file fixes.
- Match local naming and formatting; the codebase mixes research-oriented verbose names and modern helpers, so avoid unrelated style rewrites.
- Use explicit shape comments or assertions when adding tensor reshapes or batch broadcasts.
- Use `argparse` for command-line options and keep existing defaults unless a request changes behavior.
- Prefer `logging` over print statements in training and library code.
- Put reusable logic in shared helpers, but do not refactor modules merely to improve style.
- Do not add dependency manifests or packages unless the change requires one and the user requests or approves the dependency.

## Research reproducibility

- Preserve seed handling and expose a seed/seed-list option when adding stochastic behavior.
- Avoid changing default learning rates, rule names, task sizes, eta/lambda types, or checkpoint formats as an incidental side effect.
- Keep random-state/device behavior explicit. Prefer CPU by default for small smoke checks and use the existing GPU-selection helper for experiments.
- Record meaningful result changes in the relevant markdown report or README, not only in code comments.
- Never commit generated checkpoints, plots, logs, `run/`, `res/`, `data/`, or `saved_nets/` artifacts. These are ignored or experiment-local in normal use.

## Validation and tests

There is no established automated test suite or package manifest. When adding or materially changing a model, add focused test cases that protect the shared architecture contract. Prefer pytest when tests are introduced, or keep tests compatible with the repository's test framework once one exists.

Model tests should cover:

- Construction with representative input, hidden, and output sizes.
- Device placement and forward-pass output shape.
- State reset and state isolation between examples or training runs.
- Train/eval mode behavior, including finite loss and backward pass for at least one small dataset.
- Relevant eta/lambda types (`scalar`, `pre_vector`, `post_vector`, and `matrix`) where the model supports them.
- Model-specific effective-weight behavior (additive HebbFF, multiplicative MPN, or free matrix HPN) and shape preservation.
- Save/load or checkpoint round trips when checkpoint support is changed.
- One small deterministic seed-based regression or known result that detects accidental behavior changes.

Keep tests tiny and CPU-compatible. Do not make tests depend on large datasets, full NeuroGym benchmarks, or stochastic timing unless nondeterminism is the behavior under test. If no test suite exists yet, place focused tests in a `tests/` directory and add only the minimal pytest configuration needed to run them.

Choose the smallest validation that exercises the changed path:

```bash
python -m compileall -q mpn tests
python -m pytest tests/ -q
pre-commit run --all-files
```

For targeted behavior, use a direct Python smoke check or the existing script with a small setting. Examples:

```bash
python -m mpn compare --n_seeds 1
python -m mpn context --help
python -m mpn neurogym --help
```

Do not run full model training or large NeuroGym benchmarks as a substitute for targeted validation. If the environment lacks optional dependencies or tasks, report that clearly rather than replacing or removing imports.

Notebook changes are experimental. Preserve outputs only when they are intentionally updated, and prefer code-level fixes over unrelated notebook reserialization.

## Documentation

- Update `README.md` when adding, removing, renaming, or materially changing an entry-point or file.
- Update architecture/glossary documents when Hebbian equations, state shapes, or model definitions change.
- Add concise docstrings to public constructors/helpers when behavior is not obvious from the name.
- A change should include a brief summary and the exact targeted validation command(s) used.
