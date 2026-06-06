"""
HebbFF (Hebbian Feedforward, Tyulmankov et al. 2022).

The plastic modulation is *added* to the base weight:

    W_eff = W_base + A(t)
    A(t+1) = lam * A(t) + eta * post @ pre^T

Synapses can become functional from zero through co-activity alone: if
W_base[i,j] = 0, the additive term A[i,j] can still drive a nonzero
effective weight.

See `plastic_base.py` for the shared init/update/monitor machinery.
"""

from plastic_base import PlasticLayer, PlasticNet


class HebbFFLayer(PlasticLayer):
    def effective_weight(self):
        # w1: [Ny, Nx], A: [B, Ny, Nx]. Broadcasts to [B, Ny, Nx].
        return self.w1 + self.A


class HebbFF(PlasticNet):
    LayerClass = HebbFFLayer
