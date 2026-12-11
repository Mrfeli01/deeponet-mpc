"""Tests of the one-second NARX: _narx_window_lib (network, training through the
window library, storage), its CasADi step (_torch2do_mpc.narx_step_function) and the do-mpc MPC
(_narx_mpc_full_window.NarxWindowMPC). Small run folders of data_generation_parallel (5 nodes per stage)."""

from dataclasses import replace

import casadi as ca
import numpy as np
import pytest
import torch

from _deepO_window_lib import ChainedWindow, TrainingSettings, WindowData, train_window_deeponet
from _narx_window_lib import NarxStep, load_model, narx_model_name, save_model
from data_generation_parallel import COMMON, generate

N = 5
RANGES = [(0.0018, 0.0024), (0.0085, 0.0112), (760.0, 910.0), (3.5, 8.5), (0.5, 1.0)]
SMALL = replace(COMMON, n_nodes_per_stage=N, trajectory_length_min=1.0, initial_settling_min=1.0, n_workers=2)


def _quiet(message):
    pass


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    directory = tmp_path_factory.mktemp("runs")
    train = generate("train", replace(SMALL, n_trajectories=4, seed=11), directory, log=_quiet)
    validation = generate("validation", replace(SMALL, n_trajectories=2, seed=22), directory, log=_quiet)
    return WindowData([train], validation, window_seconds=1)


def _model(data):
    torch.manual_seed(0)
    model = NarxStep([16, 16], N, RANGES, branch_points_per_stage=N, activation="silu")
    model.set_normalisation(*data.normalisation())
    return model


def test_shapes_inputs_and_parameter_count(data):
    model = _model(data)
    profiles, signals = data.windows(data.train_states, data.train_signals, torch.tensor([0, 2]), torch.tensor([0, 9]))
    out = model(profiles[:, 0], signals)
    assert out.shape == (2, 2, 16 * (N + 1)) and torch.equal(out[:, 0], profiles[:, 0])
    assert model.window_seconds == 1 and model.mlp[0].in_features == 16 * N + 5
    changed = profiles[:, 0].clone()
    changed[:, N::N + 1] += 5.0                                          # the last point of each stage: not an input
    torch.testing.assert_close(model.predict_end(changed, signals), model.predict_end(profiles[:, 0], signals))
    study_narx = NarxStep([247, 247], 100, RANGES, 25)                     # the study's fine NARX (Table 1)
    assert study_narx.n_parameters() == 562_306


def test_training_storage_and_chaining(data, tmp_path):
    model = _model(data)
    settings = TrainingSettings(steps=40, batch_size=32, learning_rate=3e-3, warmup_steps=5, validation_every=20)
    history = train_window_deeponet(model, data, settings, tmp_path / "network.pt", log=_quiet)
    assert history["validation_window"][-1] < history["validation_window"][0]
    save_model(tmp_path / "m", model, {})
    loaded = load_model(tmp_path / "m")
    profiles, signals = data.windows(data.validation_states, data.validation_signals, torch.tensor([0]), torch.tensor([0]))
    torch.testing.assert_close(loaded(profiles[:, 0], signals), model(profiles[:, 0], signals))
    chained = ChainedWindow(loaded, 4)
    _, long_signals = data.windows(data.validation_states, data.validation_signals, torch.tensor([0]), torch.tensor([0]))
    four = torch.cat([long_signals] * 4, dim=1)
    with torch.no_grad():
        trajectory = chained(profiles[:, 0], four)
        torch.testing.assert_close(trajectory[:, 2], loaded.predict_end(loaded.predict_end(profiles[:, 0], long_signals),
                                                                        long_signals))
    assert narx_model_name([247, 247], 100, TrainingSettings(steps=200_000), "d", 25) == \
        "narx_1s_in50_out202_h2x247_silu_steps200k_bs512_lr0.002_seed0_d"


@pytest.mark.parametrize("symbol_type", ["SX", "MX"])
def test_casadi_step_matches_torch(data, symbol_type):
    from _torch2do_mpc import narx_step_function
    model = _model(data).double()
    step = narx_step_function(model, symbol_type)
    rng = np.random.default_rng(0)
    profile = rng.normal(10, 2, 16 * (N + 1))
    signals = np.array([0.002, 0.01, 800.0, 6.0, 0.8])
    with torch.no_grad():
        expected = model.predict_end(torch.tensor(profile[None]), torch.tensor(signals[None, None]))[0].numpy()
    np.testing.assert_allclose(np.array(step(profile, signals)).ravel(), expected, rtol=1e-10, atol=1e-9)


def test_do_mpc_model_chains_the_step(data):
    from _torch2do_mpc import narx_step_function, narx_window_do_mpc_model
    model = _model(data).double()
    do_mpc_model = narx_window_do_mpc_model(model, steps_per_move=3)
    rhs = ca.Function("rhs", [do_mpc_model._x, do_mpc_model._u, do_mpc_model._p], [do_mpc_model._rhs])
    step = narx_step_function(model)
    profile = np.random.default_rng(1).normal(10, 2, 16 * (N + 1))
    u, Pe = np.array([0.002, 0.01, 800.0, 6.0]), 0.9
    expected = profile
    for _ in range(3):
        expected = np.array(step(expected, np.r_[u, Pe])).ravel()
    np.testing.assert_allclose(np.array(rhs(profile, u, Pe)).ravel(), expected, rtol=1e-12, atol=1e-9)


def test_mpc_solves_and_respects_the_grid_bound(data):
    """A small do-mpc solve with the (briefly trained) NARX: success, input bounds, T bound on the stage-1 nodes."""
    from _narx_mpc_full_window import NarxWindowMPC, NarxWindowMPCSettings, stored_index
    model = _model(data).double()
    profile = data.validation_states[0, 30].double().numpy()
    inputs = data.validation_signals[0, 29, :4].double().numpy()
    Pe = float(data.validation_signals[0, 29, 4])
    x, Pe_symbol = ca.MX.sym("x", 16 * N), ca.MX.sym("Pe")
    objective = ca.Function("e", [x, Pe_symbol], [-x[3 * N + 2 * 8 * N // 2]])                # an H2 entry of stage 2
    mpc = NarxWindowMPC(model, NarxWindowMPCSettings(n_horizon=3, seconds_per_move=2, R_term={"T_in": 1e-3}))
    T_min = float(profile[stored_index("T", np.arange(N), N)].min()) - 20.0
    mpc.set_lb("T", T_min, nodes=np.arange(N))
    for name, (lower, upper) in zip(("F_EtOH", "F_H2O", "T_in", "P_in"), RANGES[:4]):
        mpc.set_input_bounds(name, lower, upper)
    mpc.set_economic_objective(objective, 1.0)
    mpc.add_scaling("T", 100.0)
    mpc.add_scaling("T_in", 100.0)
    mpc.setup()
    mpc.set_initial_state(profile, inputs, Pe)
    u = mpc.make_step(profile, Pe)
    d = mpc.data
    assert d["success"][-1], d["status"]
    assert all(RANGES[i][0] - 1e-8 <= u[i] <= RANGES[i][1] + 1e-8 for i in range(4))
    predicted = d["predicted_profiles"][-1]                                                  # (3, 16 N) plant nodes
    assert predicted.shape == (3, 16 * N)
    assert np.all(predicted[:, 7 * N:8 * N] >= T_min - 1e-5)                                # stage-1 temperatures


@pytest.mark.parametrize("R_term", [{"T_in": -1.0}, {"Pe": 1.0}])
def test_mpc_rejects_bad_R_term(data, R_term):
    """settings.R_term: a negative weight or an unknown input is refused in setup()."""
    from _narx_mpc_full_window import NarxWindowMPC, NarxWindowMPCSettings
    x, Pe = ca.MX.sym("x", 16 * N), ca.MX.sym("Pe")
    mpc = NarxWindowMPC(_model(data).double(), NarxWindowMPCSettings(n_horizon=3, seconds_per_move=2, R_term=R_term))
    mpc.set_economic_objective(ca.Function("e", [x, Pe], [x[0]]), 1.0)
    with pytest.raises(ValueError):
        mpc.setup()
