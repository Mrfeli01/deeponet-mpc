"""Tests of _physical_model.TrainingDataGenerator: signals, reproducibility, storage.

A small problem (10 nodes per stage, 2 min trajectories) keeps the simulation short.
"""

from dataclasses import replace

import numpy as np
import pytest

from _physical_model import SIGNAL_NAMES, GeneratorSettings, PhysicalModel, PlantIntegrator, TrainingDataGenerator

SMALL = GeneratorSettings(n_nodes_per_stage=10, trajectory_length_min=2.0, n_trajectories=3,
                          n_constant_input_trajectories=1, slow_fraction=1 / 3, seed=123, n_workers=2)


def test_signals_inside_ranges_and_piecewise_constant():
    settings = replace(SMALL, trajectory_length_min=30.0)
    generator = TrainingDataGenerator(settings)
    low = np.array([r[0] for r in settings.input_ranges] + [settings.k_scale_range[0], settings.Pe_scale_range[0]])
    high = np.array([r[1] for r in settings.input_ranges] + [settings.k_scale_range[1], 1.0])
    for index in range(4):
        signals, slow, constant = generator.trajectory_signals(index)
        assert signals.shape == (settings.n_intervals, len(SIGNAL_NAMES))
        assert np.all(signals >= low - 1e-12) and np.all(signals <= high + 1e-12)
        # piecewise constant: far fewer changes than intervals for every signal
        changes = (np.diff(signals, axis=0) != 0).sum(axis=0)
        assert np.all(changes < settings.n_intervals / 2)
    assert generator.trajectory_signals(0)[1] and not generator.trajectory_signals(1)[1]   # first third is slow
    signals, _, constant = generator.trajectory_signals(3)                                  # constant-input trajectory
    assert constant and np.all(signals[:, :4] == signals[0, :4])


def test_mean_hold_time():
    """The fast input F_EtOH changes on average every mean_hold_min[0] (geometric holds)."""
    settings = replace(SMALL, trajectory_length_min=2000.0, n_trajectories=10, slow_fraction=0.0)
    signals, _, _ = TrainingDataGenerator(settings).trajectory_signals(5)
    changes = (np.diff(signals[:, 0]) != 0).sum()
    observed_hold = settings.trajectory_length_min / changes
    # a change can redraw the same level only with probability 0, so changes = level switches
    assert abs(observed_hold / settings.mean_hold_min[0] - 1) < 0.1


def test_reproducible_with_seed():
    a = TrainingDataGenerator(SMALL).trajectory_signals(2)[0]
    b = TrainingDataGenerator(SMALL).trajectory_signals(2)[0]
    c = TrainingDataGenerator(replace(SMALL, seed=124)).trajectory_signals(2)[0]
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    generator = TrainingDataGenerator(SMALL)
    arrays = generator.generate()
    path = generator.save(arrays, tmp_path_factory.mktemp("data"), "train")
    return generator, arrays, path


def test_generated_arrays(generated):
    generator, arrays, _ = generated
    n_records = SMALL.n_intervals * SMALL.n_substeps + 1
    assert arrays["states"].shape == (4, n_records, 2 * 8 * 10)
    assert np.all(np.isfinite(arrays["states"]))
    assert arrays["is_constant_input"].tolist() == [False, False, False, True]
    # the stored trajectory equals a direct simulation of its signals
    model = PhysicalModel(10)
    integrator = PlantIntegrator(model, SMALL.sampling_time_min, SMALL.n_substeps)
    direct = integrator.simulate(arrays["states"][1, 0].astype(float), arrays["signals"][1])
    np.testing.assert_allclose(arrays["states"][1], direct, rtol=1e-4, atol=1e-4)


def test_move_grid_and_move_limit():
    """Moves only every 6 s (1 s intervals), probability 0.5 per move instant for all inputs, every
    move within +-30 % of the range and inside the range; constant-input runs constant, Pe varying
    (the settings of the 6 s data of data_generation_parallel)."""
    settings = replace(SMALL, sampling_time_min=1 / 60, n_substeps=1, trajectory_length_min=60.0,
                       n_trajectories=20, n_constant_input_trajectories=2, slow_fraction=0.0,
                       move_interval_min=0.1, mean_hold_min=(0.2, 0.2, 0.2, 0.2), large_move_probability=0.0,
                       small_move_std=0.10, max_move_fraction=0.30, slow_bound_probability=0.0)
    assert settings.intervals_per_move == 6
    generator = TrainingDataGenerator(settings)
    low, high = np.array(settings.input_ranges).T
    inputs = np.array([generator.trajectory_signals(i)[0][:, :4] for i in range(20)])     # (runs, seconds, 4)
    moves = np.diff(inputs, axis=1)                                                        # move into second k + 1
    seconds = np.nonzero((moves != 0).any(axis=(0, 2)))[0] + 1
    assert np.all(seconds % 6 == 0)                                                        # only at 6, 12, ... s
    relative = np.abs(moves) / (high - low)                                                # fraction of the range
    assert np.all(relative <= 0.30 + 1e-12) and np.isclose(relative.max(), 0.30)           # limit kept and reached
    assert np.all(inputs >= low - 1e-12) and np.all(inputs <= high + 1e-12)
    n_instants = settings.n_intervals // 6 - 1 + (settings.n_intervals % 6 > 0)
    share = (moves != 0).sum(axis=1).mean(axis=0) / n_instants                             # per input
    assert np.all(np.abs(share - 0.5) < 0.05)        # about 0.5 (slightly less: a move at a range limit is cut to 0)
    for index in (20, 21):                                                                 # constant-input runs
        signals, slow, constant = generator.trajectory_signals(index)
        assert constant and not slow and np.all(signals[:, :4] == signals[0, :4])
    pe = np.array([generator.trajectory_signals(i)[0][:, 5] for i in range(22)])
    assert (np.diff(pe, axis=1) != 0).any()                                                 # Pe still varies
    with pytest.raises(ValueError):
        replace(settings, move_interval_min=1.5 / 60).intervals_per_move                   # 1.5 s: no multiple of 1 s
