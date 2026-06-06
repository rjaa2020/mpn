"""
Shared machinery for plastic networks that compose a trainable base weight
W_base with a Hebbian modulation A.

Subclasses (HebbFF, MPN) override `effective_weight()` to specify how
W_base and A combine into the effective weight used in the forward pass:

  HebbFF (Tyulmankov et al. 2022):  W_eff = W_base + A
  MPN:                              W_eff = W_base * (1 + A)

Both share the Hebbian update rule for A:

  A(t+1) = lam * A(t) + eta * post @ pre^T

where eta and lam can be scalar, pre-/post-vector, or full matrix.

FreeNet (HPN) is a related design that drops W_base entirely (the plastic
matrix M is itself the effective weight) and lives in its own file.
"""

import logging
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from net_utils import StatefulBase, random_weight_init, xe_classifier_accuracy


class PlasticLayer(nn.Module):
    """
    Plastic feedforward layer. Maintains a trainable base weight w1 and a
    Hebbian state A. Subclasses override `effective_weight()` to specify
    how the two combine.
    """

    def __init__(self, init, verbose=True, **kwargs):
        super().__init__()

        if all([type(x) is int for x in init]) and len(init) == 2:
            Nx, Ny = init
        else:
            raise ValueError("Input format not recognized")
        self.n_inputs = Nx
        self.n_outputs = Ny

        W, b = random_weight_init([Nx, Ny], bias=True)

        self.verbose = verbose
        init_string = "Plastic layer parameters:"

        # Activation
        self.layerAct = kwargs.get("fAct", "sigmoid")
        if self.layerAct == "linear":
            self.f = None
        elif self.layerAct == "sigmoid":
            self.f = torch.sigmoid
        elif self.layerAct == "tanh":
            self.f = torch.tanh
        elif self.layerAct == "relu":
            self.f = torch.relu
        elif self.layerAct == "softmax":
            self.f = torch.softmax
        else:
            raise ValueError("fAct not recognized")
        init_string += " Activation: {} // (Nx, Ny) = ({}, {})".format(
            self.layerAct, self.n_inputs, self.n_outputs
        )

        # Cell types (80/20 Exc/Inh sign constraint on inputs)
        self.useCellTypes = kwargs.get("useCellTypes", False)
        if self.useCellTypes:
            cellTypes_np = 2 * (np.random.rand(1, self.n_inputs) > 0.2) - 1
            W[0] = np.abs(W[0]) * cellTypes_np
            self.register_buffer(
                "cellTypes", torch.tensor(cellTypes_np, dtype=torch.int32)
            )
            init_string += "\n  W: Exc-Inh // "
        else:
            init_string += "\n  "

        # Base weight w1
        self.freezeInputs = kwargs.get("freezeInputs", False)
        if self.freezeInputs:
            init_string += "W1: frozen // "
            self.register_buffer("w1", torch.tensor(W[0], dtype=torch.float))
        else:
            init_string += "W1: trainable // "
            self.w1 = nn.Parameter(torch.tensor(W[0], dtype=torch.float))

        # Bias
        self.layerBias = kwargs.get("layerBias", True)
        if self.layerBias and not self.freezeInputs:
            init_string += "Layer bias: trainable // "
            self.b1 = nn.Parameter(torch.tensor(b[0], dtype=torch.float))
        elif self.layerBias and self.freezeInputs:
            init_string += "Layer bias: frozen // "
            self.register_buffer("b1", torch.tensor(b[0], dtype=torch.float))
        else:
            init_string += "No layer bias // "
            self.register_buffer(
                "b1", torch.zeros_like(torch.tensor(b[0], dtype=torch.float))
            )

        # Sparsification mask
        self.sparsification = kwargs.get("sparsification", 0.0)
        if self.sparsification > 0:
            self.register_buffer(
                "w1Mask",
                torch.bernoulli((1 - self.sparsification) * torch.ones_like(self.w1)),
            )
        init_string += "Sparsification: {:.2f} // ".format(self.sparsification)

        # Layer noise (injected at preactivation)
        self.noiseType = kwargs.get("noiseType", None)
        self.noiseScale = kwargs.get("noiseScale", 0.0)
        if self.noiseType in ("layer",):
            init_string += "Layer noise: {} (scl: {:.1e})".format(
                self.noiseType, self.noiseScale
            )
        else:
            init_string += "Layer noise: None"

        # Hebbian update specs
        init_string += "\n  Hebbian update:"

        self.updateType = kwargs.get("updateType", "hebb")
        if self.updateType == "oja":
            init_string += " Oja-like // "
        elif self.updateType == "hebb_norm":
            init_string += " Normalized // "
        elif self.updateType == "hebb":
            init_string += " Hebbian // "
        else:
            raise ValueError("updateType: {} not recognized".format(self.updateType))

        self.hebbType = kwargs.get("hebbType", "inputOutput")
        if self.hebbType == "input":
            init_string += "Pre-Syn Only // "
        elif self.hebbType == "output":
            init_string += "Post-Syn Only // "
        elif self.hebbType == "inputOutput":
            init_string += "Pre-Post // "
        else:
            raise ValueError("hebbType: {} not recognized".format(self.hebbType))

        self.AAct = kwargs.get("AAct", None)
        if self.AAct == "tanh":
            init_string += "A Act: tanh // "
        elif self.AAct is None:
            init_string += "A Act: linear // "
        else:
            raise ValueError("AAct not recognized")

        # Initial A matrix
        self.trainableState0 = kwargs.get("trainableState0", False)
        W2, _ = random_weight_init([self.n_inputs, self.n_outputs], bias=False)
        if self.trainableState0:
            init_string += "A0: trainable"
            self.A0 = nn.Parameter(torch.tensor(W2[0], dtype=torch.float))
        else:
            init_string += "A0: random"
            self.A0 = nn.Parameter(
                torch.tensor(W2[0], dtype=torch.float), requires_grad=False
            )

        # eta/lam shapes
        self.etaType = kwargs.get("etaType", "scalar")
        if self.etaType not in ("scalar", "pre_vector", "post_vector", "matrix"):
            raise ValueError("etaType: {} not recognized".format(self.etaType))
        init_string += "\n  Eta: {} // ".format(self.etaType)

        self.lamType = kwargs.get("lamType", "scalar")
        if self.lamType not in ("scalar", "pre_vector", "post_vector", "matrix"):
            raise ValueError("lamType: {} not recognized".format(self.lamType))
        init_string += "Lam: {} // ".format(self.lamType)

        self.lamClamp = kwargs.get("lamClamp", 1.0)
        init_string += "Lambda_max: {:.2f}".format(self.lamClamp)

        if self.verbose:
            logging.info(init_string)

        self.register_buffer("A", None)
        try:
            self.reset_state(kwargs.get("batch_size", 1))
        except AttributeError as e:
            logging.warning(
                "Warning: {}. Not running reset_state() in PlasticLayer.__init__".format(e)
            )

        self.register_buffer("plastic", torch.tensor(True))
        self.register_buffer("forceAnti", torch.tensor(False))
        self.register_buffer("forceHebb", torch.tensor(False))

        self.init_hebb()

    def reset_state(self, batchSize=1):
        self.A = torch.ones(batchSize, *self.A0.shape, device=self.A0.device)
        self.A0 = self.A0.to(self.A.device)
        self.A = self.A * self.A0.unsqueeze(0)  # (B, Ny, Nx)

    def init_hebb(self):
        # eta parameter
        if self.etaType == "scalar":
            _, b_eta = random_weight_init((1, 1), bias=True)
            eta = [[[b_eta[0][0]]]]  # (1, 1, 1)
        elif self.etaType == "pre_vector":
            _, b_eta = random_weight_init([self.n_inputs, self.n_inputs], bias=True)
            eta = b_eta[0][np.newaxis, np.newaxis, :]  # (1, 1, Nx)
        elif self.etaType == "post_vector":
            _, b_eta = random_weight_init([self.n_inputs, self.n_outputs], bias=True)
            eta = b_eta[0][np.newaxis, :, np.newaxis]  # (1, Ny, 1)
        elif self.etaType == "matrix":
            w_eta, _ = random_weight_init([self.n_inputs, self.n_outputs], bias=False)
            eta = w_eta[0][np.newaxis, :, :]  # (1, Ny, Nx)

        # lam parameter (scalar inits to clamp value; others uniform in [0, clamp])
        if self.lamType == "scalar":
            lam = [[[self.lamClamp]]]
        elif self.lamType == "pre_vector":
            lam = np.random.uniform(low=0.0, high=self.lamClamp, size=(self.n_inputs,))
            lam = lam[np.newaxis, np.newaxis, :]
        elif self.lamType == "post_vector":
            lam = np.random.uniform(low=0.0, high=self.lamClamp, size=(self.n_outputs,))
            lam = lam[np.newaxis, :, np.newaxis]
        elif self.lamType == "matrix":
            lam = np.random.uniform(
                low=0.0,
                high=self.lamClamp,
                size=(self.n_outputs, self.n_inputs),
            )
            lam = lam[np.newaxis, :, :]

        # eta: optionally constrained sign via reparameterization eta = +/- exp(_eta)
        if self.forceAnti:
            if getattr(self, "eta", None) is not None:
                del self.eta
            self._eta = nn.Parameter(
                torch.log(torch.abs(torch.tensor(eta, dtype=torch.float)))
            )
            self.eta = -torch.exp(self._eta)
        elif self.forceHebb:
            if getattr(self, "eta", None) is not None:
                del self.eta
            self._eta = nn.Parameter(
                torch.log(torch.abs(torch.tensor(eta, dtype=torch.float)))
            )
            self.eta = torch.exp(self._eta)
        else:
            self._eta = nn.Parameter(
                torch.tensor(eta, dtype=torch.float),
                requires_grad=not self.freezeInputs,
            )
            self.eta = self._eta.data

        self._lam = nn.Parameter(
            torch.tensor(lam, dtype=torch.float), requires_grad=not self.freezeInputs
        )
        self.lam = self._lam.data

    def update_hebb(self, pre, post, stateOnly=False):
        """
        Apply the Hebbian update to self.A:
            A(t+1) = lam * A(t) + eta * post @ pre^T
        Optionally normalized (hebb_norm) or Oja-stabilized (oja).
        """
        self._lam.data = torch.clamp(self._lam.data, min=0.0, max=self.lamClamp)
        self.lam = self._lam

        if self.forceAnti:
            self.eta = -torch.exp(self._eta)
        elif self.forceHebb:
            self.eta = torch.exp(self._eta)
        else:
            self.eta = self._eta

        if self.hebbType == "input":
            post = torch.ones_like(post)
        elif self.hebbType == "output":
            pre = torch.ones_like(pre)

        if not self.plastic:
            return None

        outer = torch.bmm(post, pre.unsqueeze(1))  # [B, Ny, Nx]
        if self.updateType == "hebb":
            A = self.lam * self.A + self.eta * outer
            if self.AAct == "tanh":
                A = torch.tanh(A)
        elif self.updateType == "hebb_norm":
            A_tilde = self.lam * self.A + self.eta * outer
            A = A_tilde / torch.norm(A_tilde, dim=2, keepdim=True)
        elif self.updateType == "oja":
            A = self.lam * self.A + self.eta * (outer + post**2 * self.A)

        if stateOnly:
            return A
        self.A = A
        return None

    def effective_weight(self):
        """
        Return the effective weight matrix used in the forward pass.
        Shape: [B, Ny, Nx]. Subclasses must implement.
        """
        raise NotImplementedError

    def forward(self, x, debug=False, stateOnly=False):
        """
        x.shape: [B, Nx]
        Returns y.shape: [B, Ny, 1]  (kept as 3D for downstream readout to squeeze)
        """
        if self.useCellTypes:
            self.w1.data = (
                torch.clamp(self.w1.data * self.cellTypes, min=0.0, max=1e6)
                * self.cellTypes
            )

        W_eff = self.effective_weight()  # [B, Ny, Nx]
        if self.sparsification > 0:
            W_eff = self.w1Mask * W_eff

        y_tilde = torch.baddbmm(self.b1.unsqueeze(1), W_eff, x.unsqueeze(2))

        if self.noiseType in ("layer",):
            batch_noise = self.noiseScale * torch.normal(
                torch.zeros_like(y_tilde),
                1 / np.sqrt(self.n_outputs) * torch.ones_like(y_tilde),
            )
            y_tilde = y_tilde + batch_noise

        if self.layerAct == "softmax":
            y = self.f(y_tilde, -2)
        elif self.f is not None:
            y = self.f(y_tilde)
        else:
            y = y_tilde

        A = self.update_hebb(x, y, stateOnly=stateOnly)
        if stateOnly:
            return A
        if debug:
            return y_tilde, y, self.A
        return y


class PlasticNet(StatefulBase):
    """
    Wraps a PlasticLayer with a linear readout. Subclasses set `LayerClass`
    to the appropriate PlasticLayer subclass.
    """

    LayerClass = None

    def __init__(self, init, verbose=True, **kwargs):
        super().__init__()

        if self.LayerClass is None:
            raise NotImplementedError("Subclass must set LayerClass")

        if all([type(x) is int for x in init]) and len(init) == 3:
            Nx, Nh, Ny = init
        else:
            raise ValueError("Init type not recognized.")
        self.n_inputs = Nx
        self.n_hidden = Nh
        self.n_outputs = Ny

        self.verbose = verbose
        self.loss_fn = F.cross_entropy
        self.acc_fn = xe_classifier_accuracy

        self.plastic_layer = self.LayerClass(
            (self.n_inputs, self.n_hidden), verbose=verbose, **kwargs
        )
        self.eta = self.plastic_layer.eta

        init_string = "Network parameters:"

        self.fOutAct = kwargs.pop("fOutAct", "linear")
        if self.fOutAct == "linear":
            self.fOut = None
        else:
            raise ValueError("fOutAct not recognized")
        init_string += "\n  Readout act: {} // ".format(self.fOutAct)

        self.roBias = kwargs.pop("roBias", True)
        if self.roBias:
            init_string += "Readout bias: trainable // "
        else:
            init_string += "No readout bias // "

        self.outputLayer = kwargs.pop("outputLayer", "single")
        if self.outputLayer == "single":
            init_string += "Single readout // "
            self.readout = nn.Linear(in_features=Nh, out_features=Ny, bias=self.roBias)
            _xavier_init(self.readout)
        elif self.outputLayer == "double":
            init_string += "Double readout // "
            r1 = nn.Linear(in_features=Nh, out_features=Ny * 4, bias=self.roBias)
            r2 = nn.Linear(in_features=Ny * 4, out_features=Ny, bias=self.roBias)
            _xavier_init(r1)
            _xavier_init(r2)
            self.readout = nn.Sequential(r1, nn.ReLU(), r2)
        else:
            raise ValueError("outputLayer not recognized")

        # Network-level input noise (separate from layer-level preactivation noise)
        self.noiseType = kwargs.get("noiseType", None)
        self.noiseScale = kwargs.get("noiseScale", 0.0)
        if self.noiseType == "input":
            init_string += "Input noise: {} (scl: {:.1e})".format(
                self.noiseType, self.noiseScale
            )
        else:
            init_string += "Input noise: None"

        if self.verbose:
            logging.info(init_string)

        self.device = kwargs.get("device", "cuda")

    def reset_state(self, batchSize=1):
        self.plastic_layer.reset_state(batchSize=batchSize)

    def forward(self, x, debug=False, stateOnly=False):
        if self.noiseType == "input":
            batch_noise = self.noiseScale * torch.normal(
                torch.zeros_like(x),
                1 / np.sqrt(self.n_inputs) * torch.ones_like(x),
            )
            x = x + batch_noise

        outs = self.plastic_layer(x, debug=debug, stateOnly=stateOnly)
        if stateOnly:
            return outs
        if debug:
            h_tilde, h, A = outs
        else:
            h = outs

        h = h.squeeze(dim=2)
        y_tilde = self.readout(h)
        y = self.fOut(y_tilde) if self.fOut is not None else y_tilde

        if debug:
            return h_tilde.squeeze(2), h, y_tilde, y, A
        return y

    @torch.no_grad()
    def _monitor_init(
        self,
        trainBatch,
        validBatch=None,
        trainOutputMaskBatch=None,
        validOutputMask=None,
    ):
        if self.hist is None:
            self.hist = {}
        if "eta" not in self.hist:
            self.hist["eta"] = []
            self.hist["lam"] = []
        super()._monitor_init(
            trainBatch,
            validBatch,
            trainOutputMaskBatch=trainOutputMaskBatch,
            validOutputMask=validOutputMask,
        )

    @torch.no_grad()
    def _monitor(
        self,
        trainBatch,
        validBatch=None,
        out=None,
        loss=None,
        acc=None,
        trainOutputMaskBatch=None,
        validOutputMask=None,
        runValid=False,
    ):
        super()._monitor(
            trainBatch,
            validBatch,
            out=out,
            loss=loss,
            acc=acc,
            trainOutputMaskBatch=trainOutputMaskBatch,
            validOutputMask=validOutputMask,
            runValid=runValid,
        )
        if self.hist["iter"] % self.monitorFreq == 0 or runValid:
            self.hist["eta"].append(self.plastic_layer._eta.data.cpu().numpy())
            self.hist["lam"].append(self.plastic_layer._lam.data.cpu().numpy())

    def evaluate(self, batch):
        self.reset_state(batchSize=batch[0].shape[0])
        out_size = torch.Size(
            [batch[1].shape[0], batch[1].shape[1], self.n_outputs]
        )
        out = torch.empty(
            out_size, dtype=torch.float, layout=batch[1].layout, device=batch[1].device
        )
        for time_idx in range(batch[0].shape[1]):
            x = batch[0][:, time_idx, :]
            out[:, time_idx] = self(x)
        return out

    @torch.no_grad()
    def evaluate_debug(self, batch, batchMask=None, acc=True, reset=True):
        B = batch[0].shape[0]
        if reset:
            self.reset_state(batchSize=B)
        Nx = self.n_inputs
        Nh = self.n_hidden
        Ny = self.n_outputs
        T = batch[1].shape[1]
        db = {
            "x": torch.empty(B, T, Nx),
            "h_tilde": torch.empty(B, T, Nh),
            "h": torch.empty(B, T, Nh),
            "A": torch.empty(B, T, Nh, Nx),
            "Ax": torch.empty(B, T, Nh),
            "y_tilde": torch.empty(B, T, Ny),
            "out": torch.empty(B, T, Ny),
        }
        for time_idx in range(batch[0].shape[1]):
            x = batch[0][:, time_idx, :]
            db["x"][:, time_idx, :] = x
            (
                db["h_tilde"][:, time_idx, :],
                db["h"][:, time_idx, :],
                db["y_tilde"][:, time_idx, :],
                db["out"][:, time_idx, :],
                db["A"][:, time_idx, :],
            ) = self(x, debug=True)
            db["Ax"][:, time_idx, :] = torch.bmm(
                self.plastic_layer.A, x.unsqueeze(2)
            ).squeeze(2)
        if acc:
            db["acc"] = self.accuracy(
                batch,
                out=db["out"].to(self.device),
                outputMask=batchMask,
            ).item()
        return db


def _xavier_init(layer: nn.Linear):
    stdv = 1.0 / math.sqrt(layer.weight.size(1))
    layer.weight.data.uniform_(-stdv, stdv)
    if layer.bias is not None:
        layer.bias.data.uniform_(-stdv, stdv)
