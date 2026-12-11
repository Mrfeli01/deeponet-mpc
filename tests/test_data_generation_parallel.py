"""Tests of data_generation_parallel: the runs on disk (one integrator call per run) agree with
the original simulation (PlantIntegrator, a restart every interval), an interrupted set is
completed by a restart, and failing integrations fall back or are skipped.
A coarse model (5 nodes per stage) and short runs keep the tests fast."""

from dataclasses import replace

import numpy as np

from _physical_model import PhysicalModel, PlantIntegrator, ReactorParameters, TrainingDataGenerator
from data_generation_parallel import COMMON, generate, load_run_folder

SMALL = replace(COMMON, n_nodes_per_stage=5, trajectory_length_min=0.1, initial_settling_min=1.0,
                n_trajectories=3, seed=123, n_workers=2)


def _quiet(message):
    pass


def _by_field(states):
    """(records, stage, field, point); the stored profiles also have the stage inlets: their nodes only."""
    states = np.asarray(states, float)
    if states.shape[1] == 2 * 8 * 6:
        return states.reshape(len(states), 2, 8, 6)[..., 1:]
    return states.reshape(len(states), 2, 8, 5)


def test_runs_agree_with_the_original_simulation(tmp_path):
    folder = generate("small", SMALL, tmp_path, log=_quiet)
    arrays, description = load_run_folder(folder)
    assert arrays["done"].all() and not arrays["attempt"].any()
    assert arrays["states"].shape == (3, 7, 96)                     # 6 s at 1 s: 7 instants; 16 x (5 + inlet)
    assert description["integration"]["rtol"] == 1e-6

    # run 1 with the original method: restart every interval
    generator = TrainingDataGenerator(SMALL, ReactorParameters())
    model = PhysicalModel(5)
    states, signals, slow, constant = generator.simulate_trajectory(
        model, PlantIntegrator(model, SMALL.sampling_time_min, SMALL.n_substeps), 1)
    np.testing.assert_allclose(arrays["signals"][1], signals)
    error = np.abs(_by_field(arrays["states"][1]) - _by_field(states)).max(axis=(0, 1, 3))
    assert np.all(error / (np.ptp(_by_field(states), axis=(0, 1, 3)) + 1e-12) < 1e-3)


def test_restart_completes_only_missing_runs(tmp_path):
    folder = generate("small", SMALL, tmp_path, log=_quiet)
    reference = np.array(load_run_folder(folder)[0]["states"])

    # simulate an interruption: run 2 not done and its data lost
    done = np.load(folder / "done.npy", mmap_mode="r+")
    done[2] = False
    done.flush()
    states = np.load(folder / "states.npy", mmap_mode="r+")
    states[2] = 0.0
    states[0] = -1.0                                                 # marker: a done run must not be recomputed
    states.flush()
    del done, states

    messages = []
    generate("small", SMALL, tmp_path, log=messages.append)
    assert any("2 of 3 runs done, 1 to simulate" in message for message in messages)
    arrays = load_run_folder(folder)[0]
    assert arrays["done"].all()
    np.testing.assert_allclose(arrays["states"][2], reference[2], rtol=1e-6, atol=1e-6)
    assert np.all(arrays["states"][0] == -1.0)                       # untouched


def test_failing_run_gets_new_signals_then_is_skipped():
    """A failing integration: the run is simulated again with new signals of the same type
    (reproducible from the stored attempt); if every attempt fails, it is reported as failed."""
    import data_generation_parallel as g
    generator = TrainingDataGenerator(SMALL, ReactorParameters())
    g._WORKER.clear()
    g._initialise_worker(generator)
    reference = g.simulate_run(1)
    assert reference[5] == 0 and reference[6] is None

    working, calls = g._WORKER["run"], []
    def fails_first(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("IDASolve returned \"IDA_CONV_FAIL\"")
        return working(**kwargs)
    g._WORKER["run"] = fails_first
    retried = g.simulate_run(1)
    assert retried[5] == 1 and "attempt 1 succeeded" in retried[6]
    np.testing.assert_allclose(retried[2], generator.trajectory_signals(1, g.SEED_OFFSET_PER_ATTEMPT)[0])
    assert not np.allclose(retried[2], reference[2])                  # other signals ...
    assert retried[3:5] == reference[3:5]                              # ... of the same type

    def failing(**kwargs):
        raise RuntimeError("IDASolve returned \"IDA_CONV_FAIL\"")
    g._WORKER["run"] = failing
    failed = g.simulate_run(1)
    assert failed[1] is None and failed[6].startswith("failed:") and failed[6].count("attempt") == g.MAX_ATTEMPTS


def test_stage_inlets_are_the_feed_and_the_stage_1_outlet(tmp_path):
    """Point 0 of stage 1 is the feed of the model (PhysicalModel's inlet, the signals of the second
    just ended); point 0 of stage 2 is the last stage-1 node."""
    folder = generate("small", SMALL, tmp_path, log=_quiet)
    arrays = load_run_folder(folder)[0]
    profiles = np.asarray(arrays["states"][1], float).reshape(7, 2, 8, 6)
    signals = arrays["signals"][1]
    feed_signals = np.vstack([signals[:1], signals])                    # record k: signals of second k - 1
    R = ReactorParameters().gas_constant
    concentration = feed_signals[:, 3] * 1e5 / (R * feed_signals[:, 2])
    share = feed_signals[:, :2] / feed_signals[:, :2].sum(1, keepdims=True)
    np.testing.assert_allclose(profiles[:, 0, :2, 0], share * concentration[:, None], rtol=1e-6)
    assert np.all(profiles[:, 0, 2:7, 0] == 0.0)
    np.testing.assert_allclose(profiles[:, 0, 7, 0], feed_signals[:, 2], rtol=1e-6)
    np.testing.assert_array_equal(profiles[:, 1, :, 0], profiles[:, 0, :, -1])


def test_settling_with_consistent_derivatives_equals_the_ode_form():
    """The settling from the steam-filled reactor (IDAS, DAE form, consistent initial derivatives
    instead of IDACalcIC) gives the state of the ODE form settled with CVODES."""
    import data_generation_parallel as g
    generator = TrainingDataGenerator(SMALL, ReactorParameters())
    g._WORKER.clear()
    g._initialise_worker(generator)
    signals = generator.trajectory_signals(1)[0][0]
    start = g.steam_filled_state(5, signals[2], signals[3])
    model = PhysicalModel(5)
    reference = PlantIntegrator(model, SMALL.initial_settling_min, 1).step(start, signals[:2], signals[2:])
    np.testing.assert_allclose(g._settle(start, signals), reference, rtol=1e-4, atol=1e-6)
