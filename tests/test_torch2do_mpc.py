"""Tests of _torch2do_mpc: PyTorch, CasADi and do-mpc must give the same results.

All PyTorch reference values are computed in float64, so the only differences are rounding
errors (tolerance 1e-10 relative).
"""

import casadi as ca
import numpy as np
import pytest
import torch
from torch import nn

from _torch2do_mpc import ACTIVATIONS, TorchToCasadi

SIGNAL_RANGES = [(0.0018, 0.0024), (0.0085, 0.0112), (760.0, 910.0), (3.5, 8.5), (0.5, 1.0)]
RELATIVE_TOLERANCE = 1e-10

torch.manual_seed(0)


def torch_values(network, inputs):
    with torch.no_grad():
        return network(torch.tensor(inputs)).numpy()


def casadi_values(function, inputs):
    return np.vstack([np.array(function(x)).ravel() for x in inputs])


# =========================================================================== single layers and architectures

ACTIVATION_LAYERS = [nn.SiLU()]                  # the activation of the study's networks


@pytest.mark.parametrize("symbol_type", ["SX", "MX"])
@pytest.mark.parametrize("activation", ACTIVATION_LAYERS, ids=lambda a: repr(a))
def test_every_activation(activation, symbol_type):
    network = nn.Sequential(nn.Linear(4, 6), activation, nn.Linear(6, 3)).double().eval()
    # inputs on both sides of zero
    inputs = 3 * np.random.default_rng(1).standard_normal((20, 4))
    function = TorchToCasadi(network, symbol_type).function()
    np.testing.assert_allclose(casadi_values(function, inputs), torch_values(network, inputs),
                               rtol=RELATIVE_TOLERANCE, atol=1e-12)


def test_all_listed_activations_are_tested():
    assert {type(layer) for layer in ACTIVATION_LAYERS} == set(ACTIVATIONS)


@pytest.mark.parametrize("symbol_type", ["SX", "MX"])
def test_deep_nested_architecture_without_bias(symbol_type):
    network = nn.Sequential(nn.Linear(5, 16), nn.SiLU(),
                            nn.Sequential(nn.Linear(16, 16, bias=False), nn.SiLU()),
                            nn.Linear(16, 8), nn.SiLU(), nn.Linear(8, 2)).double().eval()
    translation = TorchToCasadi(network, symbol_type)
    assert (translation.n_inputs, translation.n_outputs) == (5, 2)
    inputs = np.random.default_rng(2).standard_normal((20, 5))
    np.testing.assert_allclose(casadi_values(translation.function(), inputs), torch_values(network, inputs),
                               rtol=RELATIVE_TOLERANCE, atol=1e-12)


def test_unsupported_layer_is_rejected():
    with pytest.raises(TypeError):
        TorchToCasadi(nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3)))


def test_derivatives_match_autograd():
    """The CasADi Jacobian (exact, from the expression) equals PyTorch's autograd Jacobian."""
    network = nn.Sequential(nn.Linear(4, 10), nn.SiLU(), nn.Linear(10, 3)).double().eval()
    x = ca.SX.sym("x", 4)
    jacobian = ca.Function("J", [x], [ca.jacobian(TorchToCasadi(network).expression(x), x)])
    point = np.random.default_rng(3).standard_normal(4)
    reference = torch.autograd.functional.jacobian(network, torch.tensor(point)).numpy()
    np.testing.assert_allclose(np.array(jacobian(point)), reference, rtol=1e-9, atol=1e-12)


# =========================================================================== the 30 s window DeepONet

def _small_window_deeponet(branch_points_per_stage=5):
    """A small random DeepONetWindow (10 nodes per stage, downsampled branch input), float64."""
    from _deepO_window_lib import DeepONetWindow
    torch.manual_seed(3)
    model = DeepONetWindow([12, 12], [10, 10], 6, 10, SIGNAL_RANGES, activation="silu",
                           branch_points_per_stage=branch_points_per_stage).double()
    model.set_normalisation(torch.linspace(1, 800, 8, dtype=torch.float64),
                            torch.linspace(0.5, 40, 8, dtype=torch.float64), torch.ones(8, dtype=torch.float64))
    return model


def _window_inputs(seed=0):
    rng = np.random.default_rng(seed)
    profile = rng.normal(10, 2, 16 * 11)
    signals = np.array([[0.002, 0.01, 800.0, 6.0, 0.8]]).T + rng.normal(0, 1e-3, (5, 30)) * np.array([[1e-1, 1, 1e4, 10, 10]]).T
    return profile, signals                                                           # (176,), (5, 30)


@pytest.mark.parametrize("symbol_type", ["SX", "MX"])
def test_window_deeponet_matches_torch(symbol_type):
    """Profiles on the plant nodes at chosen instants and the temperature at any point equal DeepONetWindow."""
    from _torch2do_mpc import WindowDeepONetToCasadi
    model = _small_window_deeponet()
    translated = WindowDeepONetToCasadi(model, symbol_type)
    profile, signals = _window_inputs()
    profile_t, signals_t = torch.tensor(profile[None]), torch.tensor(signals.T[None])        # (1, 176), (1, 30, 5)
    with torch.no_grad():
        stored = model(profile_t, signals_t)[0].numpy()                                     # (31, 176) every second
        points = torch.tensor([[0.0, 0.0], [0.37, 0.21], [1.0, 0.93]], dtype=torch.float64)
        at_points = model.predict_at(profile_t, signals_t, points)[0].numpy()               # (3, 8)
    for (tau, xi), expected in zip(points.numpy(), at_points):
        T_at_point = float(translated.window(np.array([tau]))(profile, signals, xi)[1])
        assert T_at_point == pytest.approx(expected[7], rel=1e-12)

    seconds = np.array([1, 6, 17, 30])
    window = translated.window(seconds / 30)
    profiles, T, slope, curvature = (np.array(v) for v in window(profile, signals, np.full(4, 0.1)))
    for j, second in enumerate(seconds):                                                     # the plant nodes of the stored layout
        # forward uses its float32 coordinate buffer (tau, xi rounded to ~1e-8): rtol 1e-9
        np.testing.assert_allclose(profiles[:, j], translated.plant_profile(stored[second]), rtol=1e-9, atol=1e-8)
    assert profiles.shape == (16 * 10, 4) and T.shape == (4, 1)


def test_window_deeponet_cold_spot_terms_are_the_derivatives():
    from _torch2do_mpc import WindowDeepONetToCasadi
    translated = WindowDeepONetToCasadi(_small_window_deeponet())
    profile, signals = _window_inputs(1)
    tau, h = np.array([0.2, 0.7]), 1e-4
    xi = np.array([0.13, 0.31])
    window = translated.window(tau)
    T, slope, curvature = (np.array(v).ravel() for v in window(profile, signals, xi)[1:])
    T_plus, T_minus = (np.array(window(profile, signals, xi + d)[1]).ravel() for d in (h, -h))
    coordinates = torch.tensor(np.stack([tau, xi], axis=1))
    with torch.no_grad():
        expected = translated.model.predict_at(torch.tensor(profile[None]), torch.tensor(signals.T[None]), coordinates)
    np.testing.assert_allclose(T, expected[0, :, 7].numpy(), rtol=1e-12)
    np.testing.assert_allclose(slope, (T_plus - T_minus) / (2 * h), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(curvature, (T_plus - 2 * T + T_minus) / h ** 2, rtol=1e-4, atol=1e-5)
    assert len(translated.window(tau, curvature=False)(profile, signals, xi)) == 3


def _held_moves(seed):
    """Signals (5, 30) held within each 6 s move: 5 random moves."""
    rng = np.random.default_rng(seed)
    moves = np.array([0.002, 0.01, 800.0, 6.0, 0.8])[:, None] * (1 + rng.normal(0, 0.05, (5, 5)))
    return np.repeat(moves, 6, axis=1)


def test_masked_window_is_the_network_on_masked_signals_and_causal():
    """Instant t in (6 m, 6 m + 6] equals DeepONetWindow on the signals with the moves after m replaced by move m;
    changing later moves leaves it unchanged; at t = 30 s masked and unmasked agree."""
    from _torch2do_mpc import WindowDeepONetToCasadi
    model = _small_window_deeponet()
    translated = WindowDeepONetToCasadi(model)
    profile, signals = _window_inputs(4)[0], _held_moves(4)
    seconds = np.array([1, 6, 7, 12.5, 24, 25, 30])
    masked = translated.masked_window(seconds / 30, seconds_per_move=6)
    profiles, T = (np.array(v) for v in masked(profile, signals, np.full(len(seconds), 0.1))[:2])
    for j, second in enumerate(seconds):
        m = int(np.ceil(second / 6)) - 1
        held = signals.copy()
        held[:, 6 * (m + 1):] = signals[:, [6 * (m + 1) - 1]]
        expected = translated.window(np.array([second / 30]))(profile, held, 0.1)
        np.testing.assert_allclose(profiles[:, j], np.array(expected[0]).ravel(), rtol=1e-12, atol=1e-9)
        assert T[j, 0] == pytest.approx(float(expected[1]), rel=1e-12)

    later = signals.copy()
    later[:, 12:] *= 1.05                                                    # moves 2, 3, 4 changed
    changed = np.array(masked(profile, later, np.full(len(seconds), 0.1))[0])
    np.testing.assert_array_equal(changed[:, :3], profiles[:, :3])           # t = 1, 6, 7 s see only moves 0, 1
    assert not np.allclose(changed[:, 3], profiles[:, 3])                   # t = 12.5 s sees move 2
    unmasked = np.array(translated.window(seconds / 30)(profile, signals, np.full(len(seconds), 0.1))[0])
    np.testing.assert_allclose(profiles[:, -1], unmasked[:, -1], rtol=1e-12, atol=1e-9)
    with pytest.raises(ValueError):
        translated.masked_window(seconds / 30, seconds_per_move=7)


def test_masked_window_needs_mx():
    """The masked window maps the branch over the moves in threads, which needs MX symbols."""
    from _torch2do_mpc import WindowDeepONetToCasadi
    translated = WindowDeepONetToCasadi(_small_window_deeponet(), symbol_type="SX")
    with pytest.raises(ValueError):
        translated.masked_window(np.array([6, 12]) / 30, 6)


def test_window_deeponet_branch_sees_only_its_points():
    """A change at a point the downsampled branch does not see (the last point of each stage) changes nothing."""
    from _torch2do_mpc import WindowDeepONetToCasadi
    translated = WindowDeepONetToCasadi(_small_window_deeponet())
    profile, signals = _window_inputs(2)
    changed = profile.copy()
    changed[10::11] += 5.0
    np.testing.assert_array_equal(np.array(translated.coefficients(profile, signals)),
                                  np.array(translated.coefficients(changed, signals)))
    np.testing.assert_allclose(translated.plant_xi[:3], np.array([1, 2, 3]) / 20)
