"""Tests of _physical_model.PlantIntegrator (CVODES over one sampling interval)."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from _physical_model import PhysicalModel, PlantIntegrator


@pytest.fixture(scope="module")
def setup():
    model = PhysicalModel(50)
    integrator = PlantIntegrator(model, sampling_time=0.1, n_substeps=10)
    state, inputs, parameters = model.operating_mode_steady_state(2)
    return model, integrator, state, inputs, parameters


def test_steady_state_is_kept(setup):
    model, integrator, state, inputs, parameters = setup
    after = integrator.step(state, inputs, parameters)
    assert np.abs(model.to_fields(after)[7] - model.to_fields(state)[7]).max() < 1e-3


def test_shapes_and_step(setup):
    model, integrator, state, inputs, parameters = setup
    interval = integrator.simulate_interval(state, inputs, parameters)
    assert interval.shape == (10, model.n_states)
    np.testing.assert_array_equal(integrator.step(state, inputs, parameters), interval[-1])
    signals = np.tile(np.concatenate([inputs, parameters]), (3, 1))
    trajectory = integrator.simulate(state, signals)
    assert trajectory.shape == (3 * 10 + 1, model.n_states)
    np.testing.assert_array_equal(trajectory[0], state)


def test_against_independent_integrator(setup):
    """A step in the ethanol feed, integrated with CVODES and with SciPy's BDF on the same rhs."""
    model, integrator, state, inputs, parameters = setup
    stepped = inputs * np.array([1.3, 1.0])
    cvodes = integrator.simulate_interval(state, stepped, parameters)
    jacobian = model.rhs.jacobian()
    rhs = lambda t, x: np.array(model.rhs(x, stepped, parameters)).ravel()
    jac = lambda t, x: np.array(jacobian(x, stepped, parameters, 0)[0])
    times = np.linspace(0, 0.1, 11)[1:]
    scipy_solution = solve_ivp(rhs, (0, 0.1), state, method="BDF", t_eval=times, jac=jac, rtol=1e-8, atol=1e-10).y.T
    # CVODES runs with rtol 1e-6 and atol 1e-8; over the 50+ internal steps of the interval the
    # error stays below 1e-4 of each field's peak, or below 1e-6 in absolute terms for fields
    # as small as acetaldehyde (~5e-4 mol/m3), whose accuracy the absolute tolerance limits.
    difference = np.abs(model.to_fields(cvodes) - model.to_fields(scipy_solution))
    peak = np.abs(model.to_fields(scipy_solution)).max(axis=(0, 2))[None, :, None]
    assert np.all(difference <= 1e-4 * peak + 1e-6)
