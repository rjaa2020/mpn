import pytest
import torch
from mpn.models import (
    create_basic_feedforward_memory_network,
    create_basic_hebbff,
    create_basic_hpn,
    create_basic_mpn,
)
from mpn.models import FreeNet, HebbFF, MPN


CONSTRUCTORS = (
    (create_basic_feedforward_memory_network, FreeNet, "scalar"),
    (create_basic_hebbff, HebbFF, "scalar"),
    (create_basic_mpn, MPN, "scalar"),
    (create_basic_hpn, FreeNet, "matrix"),
)


@pytest.mark.parametrize("constructor,network_class,rate_type", CONSTRUCTORS)
def test_basic_constructor_contract(constructor, network_class, rate_type):
    network = constructor(5, 7, 3)

    assert isinstance(network, network_class)
    assert (network.n_inputs, network.n_hidden, network.n_outputs) == (5, 7, 3)
    assert network.readout.in_features == 7
    assert network.readout.out_features == 3
    assert network.readout.bias is not None

    layer = network.mp_layer if isinstance(network, FreeNet) else network.plastic_layer
    assert layer.etaType == rate_type
    assert layer.lamType == rate_type
    assert layer.lamClamp == 1.0
    assert layer.layerBias is False
    assert network.roBias is True
    assert network.outputLayer == "single"
    assert layer.layerAct == "tanh"
    assert network.fOutAct == "linear"
    assert layer.hebbType == "inputOutput"
    assert layer.updateType == "hebb"
    assert layer.trainableState0 is False
    assert layer.noiseType is None
    assert layer.noiseScale == 0.0


@pytest.mark.parametrize("constructor,network_class,rate_type", CONSTRUCTORS)
def test_basic_network_forward_shape_and_device(constructor, network_class, rate_type):
    network = constructor(4, 6, 2, device=torch.device("cpu"), verbose=True)
    network.reset_state(batchSize=3)

    output = network(torch.ones(3, 4))

    assert output.shape == (3, 2)
    assert output.device.type == "cpu"
    assert all(parameter.device.type == "cpu" for parameter in network.parameters())


@pytest.mark.parametrize("constructor,network_class,rate_type", CONSTRUCTORS)
def test_basic_network_backward_is_finite(constructor, network_class, rate_type):
    torch.manual_seed(123)
    network = constructor(4, 5, 2)
    network.train()
    network.reset_state(batchSize=2)

    inputs = torch.tensor([[1.0, 0.0, 0.5, -1.0], [0.2, -0.3, 0.7, 1.0]])
    targets = torch.tensor([0, 1])

    network.zero_grad()
    logits = network(inputs)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()

    assert torch.isfinite(loss)
    gradients = [
        parameter.grad
        for parameter in network.parameters()
        if parameter.requires_grad
    ]
    assert any(gradient is not None for gradient in gradients)


@pytest.mark.parametrize("constructor,network_class,rate_type", CONSTRUCTORS)
def test_basic_network_reset_state_isolated(constructor, network_class, rate_type):
    torch.manual_seed(456)
    network = constructor(3, 4, 2)

    network.reset_state(batchSize=2)
    state = network.mp_layer.M if isinstance(network, FreeNet) else network.plastic_layer.A
    initial = state.detach().clone()

    assert initial.shape == (2, 4, 3)
    assert torch.equal(initial[0], initial[1])

    network.reset_state(batchSize=1)
    single = network.mp_layer.M if isinstance(network, FreeNet) else network.plastic_layer.A
    assert single.shape == (1, 4, 3)

    network.reset_state(batchSize=2)
    reset_state = network.mp_layer.M if isinstance(network, FreeNet) else network.plastic_layer.A
    assert torch.equal(reset_state, initial)


def test_hebbff_effective_weight_is_base_plus_hebbian_state():
    network = create_basic_hebbff(3, 4, 2)
    network.reset_state(batchSize=2)
    layer = network.plastic_layer

    layer.A = torch.ones(2, 4, 3)
    effective = layer.effective_weight()

    assert effective.shape == (2, 4, 3)
    assert torch.equal(effective, layer.w1.unsqueeze(0) + layer.A)


def test_mpn_effective_weight_is_base_times_one_plus_hebbian_state():
    network = create_basic_mpn(3, 4, 2)
    network.reset_state(batchSize=2)
    layer = network.plastic_layer

    layer.A = torch.ones(2, 4, 3)
    effective = layer.effective_weight()

    assert effective.shape == (2, 4, 3)
    assert torch.equal(effective, layer.w1.unsqueeze(0) * (1 + layer.A))


def test_hpn_effective_weight_is_free_matrix_state():
    network = create_basic_hpn(3, 4, 2)
    network.reset_state(batchSize=2)

    assert network.mp_layer.M.shape == (2, 4, 3)


def test_verbose_false_does_not_change_constructor_output():
    quiet = create_basic_mpn(2, 3, 1, verbose=False)
    loud = create_basic_mpn(2, 3, 1, verbose=True)

    assert isinstance(quiet, MPN)
    assert isinstance(loud, MPN)
    assert (quiet.n_inputs, quiet.n_hidden, quiet.n_outputs) == (2, 3, 1)
    assert (loud.n_inputs, loud.n_hidden, loud.n_outputs) == (2, 3, 1)
