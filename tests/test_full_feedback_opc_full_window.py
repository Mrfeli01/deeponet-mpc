"""Tests of the cold-spot evaluation of full_feedback_opc_full_window: the plant cold spot (spline through the
stage-1 inlet and nodes) and the masked controller prediction shown in the snapshots."""

import numpy as np
import pytest
import torch

import full_feedback_opc_full_window as study
from _deepOPC_full_window import plant_profile_index
from _physical_model import ReactorParameters

N = study.PLANT_NODES_PER_STAGE
SPACING = 100 * ReactorParameters().length_stage_1 / N


def _state_with_stage1_temperature(temperature_of_z):
    """A plant state (16 N) whose stage-1 temperature at node k (z = k dz) is temperature_of_z(z), others 1."""
    state = np.ones(16 * N)
    state[plant_profile_index("T", np.arange(N), N)] = temperature_of_z(SPACING * np.arange(1, N + 1))
    return state


def _steep_inlet_profile(z):
    """Like the reactor: a steep fall from the inlet over about one node spacing, the minimum at 0.35 cm, a slow rise."""
    return 780.0 + 60.0 * np.exp(-z / 0.15) + 40.0 * z


def test_plant_cold_spot_at_the_inlet_and_symmetric_minimum():
    rising = _state_with_stage1_temperature(lambda z: 800.0 + 10.0 * z)
    assert study.plant_cold_spot(rising, 790.0) == (0.0, 790.0)            # the feed is the coldest point
    centre = 20.5 * SPACING
    symmetric = _state_with_stage1_temperature(lambda z: 800.0 + 3.0 * (z - centre) ** 2)
    z, T = study.plant_cold_spot(symmetric, 900.0)
    assert z == pytest.approx(centre, abs=1e-6) and T == pytest.approx(800.0, abs=1e-6)


def test_predicted_stage1_temperature_is_the_controller_prediction():
    """The stored 6 s prediction equals WindowDeepONetToCasadi.window (unmasked) and .masked_window (masked) at Ts
    with the planned moves, at the positions z (xi = z / (2 L_1))."""
    from _deepO_window_lib import DeepONetWindow
    from _torch2do_mpc import WindowDeepONetToCasadi
    torch.manual_seed(0)
    network = DeepONetWindow([12], [10], 6, N, [(0.0018, 0.0024), (0.0085, 0.0112), (760.0, 910.0), (3.5, 8.5),
                                                (0.5, 1.0)], activation="silu", branch_points_per_stage=5).double()
    translated = WindowDeepONetToCasadi(network)
    x0 = study.stored_profile(np.random.default_rng(0).normal(10, 1, 16 * N), np.array([0.002, 0.01, 850.0, 6.0]), 0.9)
    moves = np.array([[0.0021, 0.0099, 860.0, 6.5], [0.0022, 0.0100, 880.0, 7.0], [0.0019, 0.0090, 800.0, 5.0],
                      [0.0020, 0.0095, 820.0, 6.0], [0.0023, 0.0105, 900.0, 8.0]])
    Pe, z = 0.9, np.array([0.1, 0.3, 0.9])
    xi = z / (2 * SPACING * N)
    signals = np.vstack([np.repeat(moves.T, 6, axis=1), np.full((1, 30), Pe)])
    for masked, function in ((False, translated.window(np.full(3, 0.2))),
                             (True, translated.masked_window(np.full(3, 0.2), 6))):
        expected = np.array(function(x0, signals, xi)[1]).ravel()
        predicted = study.predicted_stage1_temperature(network, x0, moves, Pe, z, masked)
        np.testing.assert_allclose(predicted, expected, rtol=1e-12)


def _random_network_and_plan():
    """A small random window DeepONet, a stored start profile and 5 planned moves (as above)."""
    from _deepO_window_lib import DeepONetWindow
    torch.manual_seed(0)
    network = DeepONetWindow([12], [10], 6, N, [(0.0018, 0.0024), (0.0085, 0.0112), (760.0, 910.0), (3.5, 8.5),
                                                (0.5, 1.0)], activation="silu", branch_points_per_stage=5).double()
    x0 = study.stored_profile(np.random.default_rng(0).normal(10, 1, 16 * N), np.array([0.002, 0.01, 850.0, 6.0]), 0.9)
    moves = np.array([[0.0021, 0.0099, 860.0, 6.5], [0.0022, 0.0100, 880.0, 7.0], [0.0019, 0.0090, 800.0, 5.0],
                      [0.0020, 0.0095, 820.0, 6.0], [0.0023, 0.0105, 900.0, 8.0]])
    return network, x0, moves, 0.9


@pytest.mark.parametrize("second", [1, 6, 7.5, 14, 22.5, 30])
def test_predicted_stage1_temperature_at_any_instant_is_the_controller_prediction(second):
    """At every instant of the window (grid study) the prediction equals .window / .masked_window at tau = s / 30."""
    from _torch2do_mpc import WindowDeepONetToCasadi
    network, x0, moves, Pe = _random_network_and_plan()
    translated = WindowDeepONetToCasadi(network)
    z = np.array([0.1, 0.3, 0.9])
    signals = np.vstack([np.repeat(moves.T, 6, axis=1), np.full((1, 30), Pe)])
    tau = np.full(3, second / 30)
    for masked, function in ((False, translated.window(tau)), (True, translated.masked_window(tau, 6))):
        expected = np.array(function(x0, signals, z / (2 * SPACING * N))[1]).ravel()
        predicted = study.predicted_stage1_temperature(network, x0, moves, Pe, z, masked, second)
        np.testing.assert_allclose(predicted, expected, rtol=1e-12)


def test_full_grid_cold_spots_are_the_minimum_of_the_prediction():
    """The post-solve cold spot at every second is the minimum of the predicted stage-1 temperature (checked
    against a 10x finer search), for the masked and the unmasked prediction."""
    network, x0, moves, Pe = _random_network_and_plan()
    z_fine = np.linspace(0.0, SPACING * N, 10 * study.COLD_SPOT_SEARCH_POINTS)
    for masked in (False, True):
        cold_spots = study.predicted_full_grid_cold_spots(network, x0, moves, Pe, masked)
        assert cold_spots.shape == (len(study.FULL_GRID_S), 2)
        for (z, T), second in zip(cold_spots[::7], study.FULL_GRID_S[::7]):
            T_fine = study.predicted_stage1_temperature(network, x0, moves, Pe, z_fine, masked, second)
            assert T == pytest.approx(T_fine.min(), abs=1e-3)
            coarse_spacing = SPACING * N / (study.COLD_SPOT_SEARCH_POINTS - 1)
            assert abs(z - z_fine[np.argmin(T_fine)]) < coarse_spacing                  # within one search step


# ----------------------------------------------------------------------------- coarse-grid NARX
def _start():
    """The common start of the paper study (inputs, settled plant state, nominal flow)."""
    folder = study.RESULTS / ("full_feedback_study_full_window_p50_60000runs_Tmin780_win30s_eval30_9min_demand_"
                              "R8.33e+05_4.12e+04_0.000133_0.12_w100_plant200_thread")
    with np.load(folder / "start.npz") as data:
        return {key: data[key] for key in data.files}


def test_controller_profile_on_the_coarse_grid():
    """The coarse controller receives every second point of the stored profile (with the stage inlets and
    outlets); a controller on the plant grid receives the stored profile itself."""
    start = _start()
    stored = study.stored_profile(start["state"], start["inputs"], 1.0)
    coarse = study.controller_profile(start["state"], start["inputs"], 1.0, N // 2)
    assert coarse.shape == (16 * (N // 2 + 1),)
    by_point = stored.reshape(2, 8, N + 1)
    np.testing.assert_array_equal(coarse.reshape(2, 8, N // 2 + 1), by_point[..., ::2])
    np.testing.assert_array_equal(study.controller_profile(start["state"], start["inputs"], 1.0, N), stored)


def test_coarse_permeate_flow_is_close_to_the_plant_flow():
    """The permeate flow summed over the 50 coarse stage-2 cells is within 1 % of the plant's (100 cells) at the
    settled start: the objective of the coarse NARX differs from the plant's only by the coarser sum."""
    start = _start()
    fine = float(study.permeate_flow_function()(start["state"], 1.0))
    coarse_state = start["state"].reshape(2, 8, N)[..., 1::2].ravel()        # nodes 2, 4, ..., 100 of each stage
    coarse = float(study.permeate_flow_function(nodes_per_stage=N // 2)(coarse_state, 1.0))
    assert coarse == pytest.approx(fine, rel=1e-2)


def test_coarse_narx_controller_bounds_its_own_grid_and_steps():
    """A small random NARX on 50 nodes per stage: the do-mpc controller bounds T at its 50 stage-1 nodes and
    returns inputs within the bounds from the downsampled start profile."""
    from _narx_window_lib import NarxStep
    torch.manual_seed(0)
    ranges = [(0.0018, 0.0024), (0.0085, 0.0112), (760.0, 910.0), (3.5, 8.5), (0.5, 1.0)]
    network = NarxStep([8], N // 2, ranges, branch_points_per_stage=25).double().eval()
    start = _start()
    permeate = study.permeate_flow_function(nodes_per_stage=N // 2)
    objective = study.demand_objective_function(permeate, float(start["nominal_flow"]), nodes_per_stage=N // 2)
    networks = {"NARX-coarse": network}
    assert study.controller_nodes("NARX-coarse", networks) == N // 2
    mpc = study.build_controller("NARX-coarse", networks, objective)
    assert len(mpc._grid_index) == N // 2                                     # T >= T_MIN at its 50 stage-1 nodes
    x0 = study.controller_profile(start["state"], start["inputs"], 1.0, N // 2)
    mpc.set_initial_state(x0, start["inputs"], 1.0)
    u = mpc.make_step(x0, 1.0)
    lower, upper = np.array(list(study.INPUT_RANGES.values())).T
    assert u.shape == (4,) and np.all(u >= lower - 1e-9) and np.all(u <= upper + 1e-9)
