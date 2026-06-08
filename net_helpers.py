"""Stub for legacy net_helpers module. Only rand_weight_init is referenced."""
import numpy as np


def rand_weight_init(n_in, n_out):
    scale = np.sqrt(2.0 / n_in)
    return np.random.randn(n_out, n_in) * scale
