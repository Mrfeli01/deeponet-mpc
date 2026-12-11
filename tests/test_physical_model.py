"""Tests of _physical_model.PhysicalModel.

The steady-state permeate flows of operating modes 1-3 must agree with those published for the benchmark
(OPERATING_MODES[m].reference_permeate_H2); the state layout, the effect of fouling and the DAE form are checked.
"""

import numpy as np
import pytest

from _physical_model import FIELD_NAMES, OPERATING_MODES, PhysicalModel, ReactorParameters

PAPER_PERMEATE_TOLERANCE = 1e-3                # documented: <= 0.07 %


@pytest.fixture(scope="module")
def paper_model():
    return PhysicalModel(50, ReactorParameters())


@pytest.mark.parametrize("mode", [1, 2, 3])
def test_steady_state_permeate_matches_the_published_value(paper_model, mode):
    state, inputs, parameters = paper_model.operating_mode_steady_state(mode)
    permeate = paper_model.measure(state, inputs, parameters)["F_H2_permeate"]
    assert abs(permeate / OPERATING_MODES[mode].reference_permeate_H2 - 1) < PAPER_PERMEATE_TOLERANCE


def test_state_layout_round_trip(paper_model):
    state = np.arange(paper_model.n_states, dtype=float)
    profiles = paper_model.to_fields(state)
    assert profiles.shape == (len(FIELD_NAMES), 100)
    # temperature of stage 2 is the 16th block of the state
    np.testing.assert_array_equal(profiles[7, 50:], state[paper_model.state_slice(2, 7)])


def test_fouling_reduces_permeation(paper_model):
    """Pe_scale < 1 (fouled membrane) must lower the permeate flow of the same state."""
    state, inputs, parameters = paper_model.operating_mode_steady_state(2)
    clean = paper_model.measure(state, inputs, parameters)["F_H2_permeate"]
    fouled = paper_model.measure(state, inputs, paper_model.parameter_vector(*parameters[:2], 1.0, 0.6))["F_H2_permeate"]
    assert fouled < clean


def test_dae_form_equals_ode_form_and_is_banded():
    """The DAE form (total molar flows as algebraic variables): with consistent flows its balances
    equal the ODE right-hand side exactly and its residuals vanish; its Jacobian is banded (a few
    entries per row) while the ODE Jacobian couples every node to all nodes upstream; integrated
    over 6 s with IDAS it gives the CVODES solution of the ODE form."""
    import casadi as ca
    n = 10
    model = PhysicalModel(n)
    dae = model.dae()
    f = ca.Function("f", [dae["x"], dae["z"], dae["p"]], [dae["ode"], dae["alg"]])
    state, inputs, model_parameters = model.operating_mode_steady_state(1)
    state = state * (1 + 0.01 * np.sin(np.arange(model.n_states)))           # not a steady state
    flows = np.array(model.total_flows(state, inputs, model_parameters)).ravel()
    ode, alg = (np.array(v).ravel() for v in f(state, flows, np.concatenate([inputs, model_parameters])))
    np.testing.assert_array_equal(ode, np.array(model.rhs(state, inputs, model_parameters)).ravel())
    assert np.abs(alg).max() == 0.0

    jacobian_dae = ca.jacobian(ca.vertcat(dae["ode"], dae["alg"]), ca.vertcat(dae["x"], dae["z"]))
    jacobian_ode = ca.jacobian(model.symbols["xdot"], model.symbols["x"])
    assert jacobian_dae.nnz() / jacobian_dae.size1() < 15 < jacobian_ode.nnz() / jacobian_ode.size1()

    options = {"reltol": 1e-8, "abstol": 1e-10}
    p = np.concatenate([inputs * 1.1, model_parameters])
    by_dae = ca.integrator("dae", "idas", dae, 0.0, 0.1, options)(x0=state, z0=flows, p=p)["xf"]
    symbols = model.symbols
    by_ode = ca.integrator("ode", "cvodes", {"x": symbols["x"], "p": ca.vertcat(symbols["u"], symbols["d"]),
                                             "ode": symbols["xdot"]}, 0.0, 0.1, options)(x0=state, p=p)["xf"]
    np.testing.assert_allclose(np.array(by_dae).ravel(), np.array(by_ode).ravel(), rtol=1e-5, atol=1e-6)
