"""Tests of _deepOPC_full_window: settings and helpers, the configuration checks of
FullWindowExactPathConOPC, and small solves with the paper's window DeepONet from the common start of
the closed-loop study (skipped if the model or the start are not there) that must satisfy every
constraint of the OCP."""

import casadi as ca
import numpy as np
import pytest

import full_feedback_opc_full_window as study
from _deepOPC_full_window import (COLD_SPOT, FullWindowExactPathConOPC, FullWindowOPCSettings,
                                  plant_profile_index)

TRAINED = study.HERE / "models" / study.DEEPONET_MODEL                  # the paper's window DeepONet
START = study.STUDY / "start.npz"                                       # the common start of the closed-loop runs


# --------------------------------------------------------------------------- helpers and settings

def test_plant_profile_index_layout():
    # [stage][field][node] with 100 nodes per stage: T (field 7) at stage-1 node 0 is entry 700;
    # H2 (field 3) at node 199 (stage 2, node 99)
    assert plant_profile_index("T", [0], 100)[0] == 700
    assert plant_profile_index("H2", [199], 100)[0] == 800 + 3 * 100 + 99


def test_default_evaluation_instants():
    assert FullWindowOPCSettings().evaluation_instants_s == tuple(range(1, 31))
    assert FullWindowOPCSettings().seconds_per_move == 6


# --------------------------------------------------------------------------- configuration checks

class _FakeModel:
    """Enough of WindowDeepONetToCasadi for the configuration checks (no solve)."""
    nodes_per_stage, window_seconds, n_profile = 100, 30, 1616


def test_configuration_errors():
    mpc = FullWindowExactPathConOPC(_FakeModel(), FullWindowOPCSettings(manipulated_inputs=("T_in",)))
    with pytest.raises(ValueError):
        mpc.set_lb("T", 700.0)                                   # state bounds need nodes
    with pytest.raises(ValueError):
        mpc.set_ub("T", 900.0, nodes=[200])                      # node index out of range
    with pytest.raises(ValueError):
        mpc.set_input_bounds("F_EtOH", 0.001, 0.003)             # not manipulated here
    with pytest.raises(ValueError):
        mpc.set_lb(COLD_SPOT, 700.0, nodes=[3])                  # the cold spot has no nodes
    with pytest.raises(ValueError):
        mpc.set_objective("H2", [199], 1.0, 30.0, kind="final")
    x, Pe = ca.MX.sym("x", 800), ca.MX.sym("Pe")
    with pytest.raises(ValueError):                              # a 50-node profile does not fit
        mpc.set_economic_objective(ca.Function("bad", [x, Pe], [x[0]]), -1.0)


@pytest.mark.parametrize("settings", [FullWindowOPCSettings(seconds_per_move=7, R_term={"T_in": 1.0}),  # 7 s: not a divisor of 30 s
                                      FullWindowOPCSettings(evaluation_instants_s=(0.0, 6.0), R_term={"T_in": 1.0}),
                                      FullWindowOPCSettings(evaluation_instants_s=(6.0, 31.0), R_term={"T_in": 1.0}),
                                      FullWindowOPCSettings(R_term={"T_in": -1.0}),               # negative weight
                                      FullWindowOPCSettings(manipulated_inputs=("T_in",),         # not manipulated
                                                            R_term={"T_in": 1.0, "P_in": 1.0})])
def test_setup_rejects_bad_settings(settings):
    mpc = FullWindowExactPathConOPC(_FakeModel(), settings)
    mpc.set_lb(COLD_SPOT, 700.0)
    with pytest.raises(ValueError):
        mpc.setup()


def test_setup_flags():
    mpc = FullWindowExactPathConOPC(_FakeModel())
    with pytest.raises(RuntimeError):                            # no cold-spot limit
        mpc.setup()
    mpc.set_lb(COLD_SPOT, 700.0)
    with pytest.raises(RuntimeError):                            # no objective
        mpc.setup()
    mpc.set_objective("H2", [199], 1.0, 30.0)
    mpc.set_lb("T", 900.0, nodes=[10])
    mpc.set_ub("T", 800.0, nodes=[10])
    with pytest.raises(ValueError):                              # contradicting bounds
        mpc.setup()
    with pytest.raises(RuntimeError):                            # make_step before setup
        mpc.make_step(np.zeros(1616), 1.0)


# --------------------------------------------------------------------------- solves with the trained window DeepONet

@pytest.fixture(scope="module")
def trained():
    """The CasADi DeepONet, and the stored start profile (1616), the start inputs (4) and Pe = 1 of the study."""
    if not TRAINED.exists() or not START.exists():
        pytest.skip("the paper's window DeepONet or the common start of the study not available")
    from _deepO_window_lib import load_model
    from _torch2do_mpc import WindowDeepONetToCasadi
    with np.load(START) as data:
        inputs, state = np.asarray(data["inputs"], float), np.asarray(data["state"], float)
    Pe = 1.0
    profile = study.stored_profile(state, inputs, Pe)                     # plant state + the stage inlets
    return WindowDeepONetToCasadi(load_model(TRAINED).double()), profile, inputs, Pe


def _solve(trained, T_min, instants=(6, 12, 18, 24, 30), steps=2, mpc_class=FullWindowExactPathConOPC):
    model, profile, inputs, Pe = trained
    settings = FullWindowOPCSettings(evaluation_instants_s=instants, manipulated_inputs=("F_EtOH", "T_in"),
                                     R_term={"F_EtOH": 1e4, "T_in": 1e-3})
    mpc = mpc_class(model, settings)
    mpc.set_lb(COLD_SPOT, T_min)
    mpc.set_input_bounds("F_EtOH", 0.0018, 0.0024)
    mpc.set_input_bounds("T_in", 760.0, 910.0)
    mpc.set_ub("T", 905.0, nodes=[199])
    reference = float(model.plant_profile(profile)[plant_profile_index("H2", [199], 100)][0]) + 2.0
    mpc.set_objective("H2", nodes=[199], weight=1.0, reference=reference)
    mpc.set_objective("H2", nodes=[199], weight=1.0, reference=reference, kind="terminal")
    mpc.add_scaling("T", 100.0)
    mpc.add_scaling("T_in", 100.0)
    mpc.add_scaling("F_EtOH", 1e-3)
    mpc.setup()
    mpc.set_initial_state(profile, inputs, Pe)
    for _ in range(steps):
        u = mpc.make_step(profile, Pe)
    return mpc, u


def test_solution_satisfies_all_constraints(trained):
    model, profile, inputs, Pe = trained
    mpc, u = _solve(trained, T_min=700.0)
    d = mpc.data
    assert all(d["success"]), d["status"]
    assert u[1] == inputs[1] and u[3] == inputs[3]                       # non-manipulated inputs unchanged
    assert 0.0018 - 1e-9 <= u[0] <= 0.0024 + 1e-9 and 760 - 1e-6 <= u[2] <= 910 + 1e-6

    # the window signals of the last solution: move m held for 6 s
    moves = d["predicted_inputs"][-1]                                     # (5, 2)
    signals = np.array([[moves[s // 6, 0], inputs[1], moves[s // 6, 1], inputs[3], Pe] for s in range(30)]).T
    instants = np.array(mpc.settings.evaluation_instants_s, float)
    window = model.window(instants / 30)
    profiles, T, slope, curvature = (np.array(v) for v in window(profile, signals, d["cold_spot_xi"][-1]))
    np.testing.assert_allclose(T.ravel(), d["cold_spot_T"][-1], atol=1e-4)
    assert np.all(np.abs(slope) < 1e-3)
    assert np.all(curvature >= mpc.settings.curvature_min - 1e-6)
    assert np.all(d["cold_spot_T"][-1] >= 700.0 - 1e-6)
    np.testing.assert_allclose(profiles.T, d["predicted_profiles"][-1], atol=1e-8)
    assert np.all(profiles[plant_profile_index("T", [199], 100)[0]] <= 905.0 + 1e-6)

    # the cold spot is the minimum of the predicted stage-1 temperature on a dense grid
    import torch
    dense_xi = np.linspace(0.0, 0.5, 201)
    for j, tau in enumerate(instants / 30):
        coordinates = torch.tensor(np.stack([np.full_like(dense_xi, tau), dense_xi], axis=1))
        with torch.no_grad():
            dense = model.model.predict_at(torch.tensor(profile[None]), torch.tensor(signals.T[None]), coordinates)
        assert d["cold_spot_T"][-1][j] <= float(dense[0, :, 7].min()) + 1e-3


def test_active_cold_spot_limit(trained):
    """With T_min above the free cold-spot temperature the limit becomes active."""
    first = _solve(trained, T_min=700.0, steps=1)[0].data["cold_spot_T"][-1]
    T_min = float(np.min(first)) + 5.0
    mpc, _ = _solve(trained, T_min=T_min, steps=1)
    assert mpc.data["success"][-1], mpc.data["status"]
    assert np.min(mpc.data["cold_spot_T"][-1]) == pytest.approx(T_min, abs=1e-3)


def test_tvp_at_the_evaluation_instants(trained):
    """p_tv is evaluated at t_now + t_j, and the economic term sees it."""
    model, profile, inputs, Pe = trained
    mpc = FullWindowExactPathConOPC(model, FullWindowOPCSettings(evaluation_instants_s=(6, 30),
                                                                 manipulated_inputs=("T_in",), R_term={"T_in": 1e-3}))
    x, Pe_symbol, p = ca.MX.sym("x", 1600), ca.MX.sym("Pe"), ca.MX.sym("p")
    mpc.set_economic_objective(ca.Function("e", [x, Pe_symbol, p], [p * x[plant_profile_index("H2", [199], 100)[0]]]),
                               -1.0)
    mpc.set_lb(COLD_SPOT, 700.0)
    mpc.set_input_bounds("T_in", 760.0, 910.0)
    mpc.set_tvp(1)
    mpc.set_tvp_fun(lambda t_min: [60 * t_min])                         # seconds since the start
    mpc.setup()
    mpc.set_initial_state(profile, inputs, Pe)
    mpc.make_step(profile, Pe)
    mpc.make_step(profile, Pe)
    np.testing.assert_allclose(mpc.data["tvp"][0].ravel(), [6.0, 30.0])
    np.testing.assert_allclose(mpc.data["tvp"][1].ravel(), [12.0, 36.0])            # one move (6 s) later


def test_masked_mpc_uses_the_causal_prediction(trained):
    """MaskedFullWindowExactPathConOPC solves; its cold spot and profiles are those of masked_window with the
    solution's moves; the prediction at t_j does not depend on the moves after t_j."""
    from _deepOPC_full_window import MaskedFullWindowExactPathConOPC
    model, profile, inputs, Pe = trained
    instants = (3, 6, 12, 18, 24, 30)
    mpc, u = _solve(trained, T_min=700.0, instants=instants, mpc_class=MaskedFullWindowExactPathConOPC)
    d = mpc.data
    assert all(d["success"]), d["status"]
    moves = d["predicted_inputs"][-1]                                     # (5, 2)
    signals = np.array([[moves[s // 6, 0], inputs[1], moves[s // 6, 1], inputs[3], Pe] for s in range(30)]).T
    masked = model.masked_window(np.array(instants) / 30, 6)
    profiles, T, slope, curvature = (np.array(v) for v in masked(profile, signals, d["cold_spot_xi"][-1]))
    np.testing.assert_allclose(T.ravel(), d["cold_spot_T"][-1], atol=1e-4)
    np.testing.assert_allclose(profiles.T, d["predicted_profiles"][-1], atol=1e-8)
    assert np.all(np.abs(slope) < 1e-3) and np.all(d["cold_spot_T"][-1] >= 700.0 - 1e-6)
    later = signals.copy()
    later[2, 6:] = 760.0                                                  # T_in of moves 1 .. 4 to its lower bound
    changed = np.array(masked(profile, later, d["cold_spot_xi"][-1])[1]).ravel()
    np.testing.assert_array_equal(changed[:2], T.ravel()[:2])             # t = 3, 6 s: only move 0
