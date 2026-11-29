# MPN Repository Guide

This repository contains experiments, models, and utilities for studying plastic neural networks on delayed decision-making tasks.

## Quick Start

1. Activate your environment, for example:

	```bash
	conda activate mpn
	```

2. Run one of the main entry points from the repository root:

	```bash
	python main_contextdelaydm.py --train --plot_acc
	python compare_uniform_vs_heteta.py --n_seeds 5
	python main_neurogym.py --train --plot_acc
	python contextdelaydm_gui.py
	```

3. Open `mpn_demonstration.ipynb` in Jupyter if you want an interactive walkthrough.

## File Guide

| File | What it does |
|---|---|
| analysis.py | Fixed-point analysis helper for stateful networks. It freezes a trained network, optimizes hidden states, and reports fixed-point speeds and losses. |
| architecture_parameter_counts.md | Notes the parameter counts for HebbFF, MPN, and HPN under different eta and lambda configurations. |
| basic_networks.py | Convenience constructors for basic feedforward memory, HebbFF, MPN, and HPN models. |
| compare_uniform_vs_heteta.py | Runs a three-way comparison on contextdelaydm to isolate the effect of heterogeneous eta, optionally across multiple seeds, and plots the results. |
| contextdelaydm_gui.py | Tkinter GUI for generating contextdelaydm and multidelaydm trials interactively and visualizing their inputs, targets, and metadata. |
| FreeNet.py | Implements HPN, where the plastic matrix itself acts as the effective weight with no fixed backbone matrix. |
| HebbFF.py | Implements Hebbian Feedforward networks, where plasticity is added to a learned base weight. |
| main_contextdelaydm.py | Main training script for contextdelaydm experiments. Builds networks, trains HPN, MPN, and HebbFF, evaluates accuracy, and can save checkpoints. |
| main_neurogym.py | Training script for NeuroGym tasks. Builds datasets from NeuroGym environments, trains supported network types, and can evaluate or save them. |
| mpn_demonstration.ipynb | Jupyter notebook for experimenting with the models and demonstrating the repository’s plastic network behavior. |
| mpn_tasks.py | Defines the custom delayed decision-making task generators and trial-building utilities used by the contextdelaydm experiments. |
| MPN.py | Implements the multiplicative plastic network, where the Hebbian state modulates the base weight multiplicatively. |
| net_helpers.py | Small compatibility helper module; currently provides a legacy random weight initializer used by older code paths. |
| net_utils.py | Shared network utilities, including model construction, dataset conversion, saving and loading, logging, and helper functions for training and evaluation. |
| plastic_base.py | Shared base implementation for HebbFF and MPN layers and networks, including Hebbian state initialization, updates, training, and evaluation logic. |
| plot_util.py | Plotting utilities for task accuracy, plastic-state norms, and animation of plastic patterns. |
| utility.py | General utility functions used across the training scripts, including logging, GPU selection, figure saving, and dataset conversion helpers. |

## Project Structure At A Glance

- Model definitions: FreeNet.py, HebbFF.py, MPN.py, plastic_base.py
- Training entry points: main_contextdelaydm.py, main_neurogym.py, compare_uniform_vs_heteta.py
- Task generation and visualization: mpn_tasks.py, contextdelaydm_gui.py, plot_util.py
- Analysis and reporting: analysis.py, architecture_parameter_counts.md
- Shared helpers: net_utils.py, net_helpers.py, utility.py
- Demonstration notebook: mpn_demonstration.ipynb

## Notes

- The HPN, MPN, and HebbFF implementations share most of their training and evaluation machinery through the shared base modules.
- The contextdelaydm scripts are the main entry points for the experiments discussed in the parameter-count notes.

## Maintenance Note

- If you add, remove, or materially change a file, update this README in the same change so the File Guide and Quick Start stay current.