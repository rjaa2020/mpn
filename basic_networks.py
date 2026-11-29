"""Convenience constructors for small feedforward memory networks."""

from typing import Callable, TypeVar

import torch
from torch import nn

from FreeNet import FreeNet
from HebbFF import HebbFF
from MPN import MPN

NetworkT = TypeVar("NetworkT", bound=nn.Module)


def _create_basic_network(
    network_class: Callable[..., NetworkT],
    input_size: int,
    hidden_size: int,
    output_size: int,
    *,
    rate_type: str,
    device: str | torch.device,
    verbose: bool,
) -> NetworkT:
    network = network_class(
        [input_size, hidden_size, output_size],
        verbose=verbose,
        etaType=rate_type,
        lamType=rate_type,
        lamClamp=1.0,
        layerBias=False,
        roBias=True,
        outputLayer="single",
        fAct="tanh",
        fOutAct="linear",
        hebbType="inputOutput",
        updateType="hebb",
        trainableState0=False,
        batch_size=1,
        noiseType=None,
        noiseScale=0.0,
        device=str(device),
    )
    return network.to(device)


def create_basic_feedforward_memory_network(
    input_size: int,
    hidden_size: int,
    output_size: int,
    *,
    device: str | torch.device = "cpu",
    verbose: bool = False,
) -> FreeNet:
    """Create a small uniform-rate feedforward memory network."""
    return _create_basic_network(
        FreeNet,
        input_size,
        hidden_size,
        output_size,
        rate_type="scalar",
        device=device,
        verbose=verbose,
    )


def create_basic_hebbff(
    input_size: int,
    hidden_size: int,
    output_size: int,
    *,
    device: str | torch.device = "cpu",
    verbose: bool = False,
) -> HebbFF:
    """Create a small HebbFF with scalar eta and lambda."""
    return _create_basic_network(
        HebbFF,
        input_size,
        hidden_size,
        output_size,
        rate_type="scalar",
        device=device,
        verbose=verbose,
    )


def create_basic_mpn(
    input_size: int,
    hidden_size: int,
    output_size: int,
    *,
    device: str | torch.device = "cpu",
    verbose: bool = False,
) -> MPN:
    """Create a small MPN with scalar eta and lambda."""
    return _create_basic_network(
        MPN,
        input_size,
        hidden_size,
        output_size,
        rate_type="scalar",
        device=device,
        verbose=verbose,
    )


def create_basic_hpn(
    input_size: int,
    hidden_size: int,
    output_size: int,
    *,
    device: str | torch.device = "cpu",
    verbose: bool = False,
) -> FreeNet:
    """Create a small HPN with per-synapse eta and lambda."""
    return _create_basic_network(
        FreeNet,
        input_size,
        hidden_size,
        output_size,
        rate_type="matrix",
        device=device,
        verbose=verbose,
    )
