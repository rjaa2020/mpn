"""
MPN (Multiplicative Plasticity Network).

The plastic modulation *multiplies* the base weight:

    W_eff = W_base * (1 + A)
    A(t+1) = lam * A(t) + eta * post @ pre^T

The Hebbian term scales the existing connection. If W_base[i,j] = 0 then
no amount of co-activity will ever make that synapse functional, which is
the structural distinction from HebbFF.

See `plastic_base.py` for the shared init/update/monitor machinery.
"""

from plastic_base import PlasticLayer, PlasticNet


class MPNLayer(PlasticLayer):
    def effective_weight(self):
        # w1: [Ny, Nx], A: [B, Ny, Nx]. Broadcasts to [B, Ny, Nx].
        return self.w1 * (1 + self.A)


class MPN(PlasticNet):
    LayerClass = MPNLayer
