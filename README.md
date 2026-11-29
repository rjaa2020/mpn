# MPN Repository Guide

This repository contains experiments, models, and utilities for studying plastic neural networks on delayed decision-making tasks.

## Quick Start

1. Activate your environment, for example:

	```bash
	conda activate mpn
	```

2. Run an entry point from the repository root:

	```bash
	python -m mpn context --train --plot_acc
	python -m mpn compare --n_seeds 5
	python -m mpn neurogym --train --plot_acc
	python -m mpn gui
	```

3. Open `mpn_demonstration.ipynb` in Jupyter if you want an interactive walkthrough.

Use `python -m mpn --help` to list commands and
`python -m mpn <command> --help` for command-specific options. Import models
from `mpn` or implementation helpers from modules such as `mpn.models` and
`mpn.tasks`.

See [EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md) for Mermaid diagrams, an
overview of experiment/data flow, and instructions for adding a runner.

Experiment and GUI commands log to the console and append to `log/<command>/stdout.txt`
(NeuroGym logs additionally include the network and parameter type). Errors in
CLI commands include a logged traceback; model and task progress uses Python's
`logging` module rather than direct console prints.

## File Guide

| File | What it does |
|---|---|
| AGENTS.md | Repository-wide implementation, validation, and reproducibility instructions for coding agents. |
| `.github/copilot-instructions.md` | Concise repository instructions for GitHub Copilot. |
| EXPERIMENT_GUIDE.md | Short guide to the experiment architecture, CLI, task support, and creating experiments. |
| `mpn/analysis.py` | Fixed-point analysis helper for stateful networks. It freezes a trained network, optimizes hidden states, and reports fixed-point speeds and losses. |
| architecture_parameter_counts.md | Notes the parameter counts for HebbFF, MPN, and HPN under different eta and lambda configurations. |
| `mpn/experiments.py` | Context-delay training, eta comparisons, and NeuroGym experiment runners. |
| `mpn/gui.py` | Task explorer and human-facing context-delay interfaces. |
| `mpn/models.py` | HPN, HebbFF, and MPN models, shared plasticity machinery, and convenience constructors. |
| mpn_demonstration.ipynb | Small, executable walkthrough of the current package models and training API. |
| `legacy/mpn_demonstration_legacy.ipynb` | Preserved Colab-era notebook; it depends on external modules not included in this repository. |
| `mpn/net_utils.py` | Shared network base classes, model construction, checkpointing, and training helpers. |
| `mpn/support.py` | Dataset conversion, experiment helpers, logging, and plotting functions. |
| `mpn/tasks.py` | Custom delayed decision-making task generators and trial-building utilities. |

## Project Structure At A Glance

- Package modules and the unified command-line interface: `mpn/`
- Model definitions: `mpn/models.py`
- Task generation and visualization: `mpn/tasks.py`, `mpn/gui.py`, `mpn/support.py`
- Analysis and reporting: `mpn/analysis.py`, `architecture_parameter_counts.md`
- Shared helpers: `mpn/net_utils.py`, `mpn/support.py`
- Demonstration notebook: mpn_demonstration.ipynb

## Notes

- The HPN, MPN, and HebbFF implementations share plasticity and training machinery in `mpn/models.py` and `mpn/net_utils.py`.
- The contextdelaydm scripts are the main entry points for the experiments discussed in the parameter-count notes.

## Maintenance Note

- If you add, remove, or materially change a file, update this README in the same change so the File Guide and Quick Start stay current.