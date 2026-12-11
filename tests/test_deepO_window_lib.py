"""Tests of _deepO_window_lib: coordinates and layout, the network (DeepONetWindow), the window data
(WindowData), training, free running, storage and plots. The data are small run folders made with
data_generation_parallel (5 nodes per stage, 1 min runs, i.e. 31 window starts of 30 s)."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from _deepO_window_lib import ChainedWindow, DeepONetWindow, TrainingSettings, WindowData, axial_coordinates, coarse_point_index, restarted_errors, restarted_prediction, load_model, model_name, save_model, to_fields, train_window_deeponet, trunk_coordinates
from data_generation_parallel import COMMON, generate, load_run_folder

N = 5                                                                # nodes per stage
RANGES = [(0.0018, 0.0024), (0.0085, 0.0112), (760.0, 910.0), (3.5, 8.5), (0.5, 1.0)]
SMALL = replace(COMMON, n_nodes_per_stage=N, trajectory_length_min=1.0, initial_settling_min=1.0, n_workers=2)


def _quiet(message):
    pass


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    directory = tmp_path_factory.mktemp("runs")
    train = generate("train", replace(SMALL, n_trajectories=4, seed=11), directory, log=_quiet)
    validation = generate("validation", replace(SMALL, n_trajectories=2, seed=22), directory, log=_quiet)
    return train, validation


@pytest.fixture(scope="module")
def data(folders):
    return WindowData([folders[0]], folders[1])


def _model(data):
    torch.manual_seed(0)
    model = DeepONetWindow([16, 16], [12], 8, data.nodes_per_stage, RANGES)
    model.set_normalisation(*data.normalisation())
    return model


# ----------------------------------------------------------------------------- coordinates and layout

def test_coordinates_and_layout():
    xi = axial_coordinates(N)
    assert xi[0] == 0.0 and xi[N] == 0.5 and xi[N + 1] == 0.5 and xi[-1] == 1.0     # inlets and outlets
    assert trunk_coordinates(N).shape == (31, 2 * (N + 1), 2)
    stored = np.arange(16 * (N + 1))                                                 # [stage][field][point]
    fields = to_fields(stored, N)
    assert fields.shape == (8, 2 * (N + 1))
    assert fields[7, N + 1] == (1 * 8 + 7) * (N + 1)                                 # T, stage 2, point 0


# ----------------------------------------------------------------------------- network

def test_network_outputs_and_layout(data):
    model = _model(data)
    profile, signals = data.windows(data.train_states, data.train_signals, torch.tensor([0, 1]), torch.tensor([0, 5]))
    out = model(profile[:, 0], signals)
    assert out.shape == (2, 31, 16 * (N + 1))
    # the same values at the grid points through predict_at: the stored layout is right
    at = model.predict_at(profile[:, 0], signals, model.coordinates.reshape(-1, 2)).reshape(2, 31, 2 * (N + 1), 8)
    np.testing.assert_allclose(to_fields(out.detach().numpy(), N), at.detach().numpy().transpose(0, 1, 3, 2),
                               rtol=1e-5, atol=1e-4)
    assert model.n_parameters() > 0


# ----------------------------------------------------------------------------- data

def test_window_data(data, folders):
    arrays = load_run_folder(folders[0])[0]
    assert data.train_states.dtype == torch.float16 and data.validation_states.dtype == torch.float32
    assert data.train_states.shape == (4, 61, 16 * (N + 1)) and data.nodes_per_stage == N

    profiles, signals = data.windows(data.train_states, data.train_signals, torch.tensor([2]), torch.tensor([7]))
    np.testing.assert_allclose(profiles[0].numpy(), arrays["states"][2, 7:38], rtol=2e-3, atol=1e-6)   # float16
    np.testing.assert_allclose(signals[0].numpy(), arrays["signals"][2, 7:37][:, [0, 1, 2, 3, 5]], rtol=1e-6)

    # Delta_f: RMS change over 30 s (from every 10th run: here run 0)
    mean, std, change = data.normalisation()
    states = data.train_states[::10].float().numpy().reshape(1, 61, 2, 8, N + 1)
    expected = np.sqrt(((states[:, 30:] - states[:, :-30]) ** 2).mean(axis=(0, 1, 2, 4)))
    np.testing.assert_allclose(change.numpy(), expected, rtol=1e-4)
    np.testing.assert_allclose(mean.numpy(), states.mean(axis=(0, 1, 2, 4)), rtol=1e-4)

    generator = torch.Generator().manual_seed(0)
    profiles, signals = data.random_windows(64, generator)
    assert profiles.shape == (64, 31, 16 * (N + 1)) and signals.shape == (64, 30, 5)
    run, start = data.validation_windows()
    assert len(run) == 2 * 4 and int(start.max()) == 30                          # starts 0, 10, 20, 30


def test_alternating_training_folders(folders, tmp_path_factory):
    """alternate_every = K: one training folder held at a time; load_group swaps it in place, and the
    training loop switches to the next folder every K steps."""
    second = generate("train_b", replace(SMALL, n_trajectories=4, seed=33), tmp_path_factory.mktemp("runs_b"),
                      log=_quiet)
    data = WindowData([folders[0], second], folders[1], alternate_every=10)
    first_states = load_run_folder(folders[0])[0]["states"]
    assert data.train_states.shape == (4, 61, 16 * (N + 1)) and data.group == 0
    np.testing.assert_allclose(data.train_states.float().numpy(), first_states, rtol=2e-3, atol=1e-6)
    held = data.train_states.data_ptr()
    data.load_group(1)
    assert data.group == 1 and data.train_states.data_ptr() == held                  # the same tensor, refilled
    np.testing.assert_allclose(data.train_states.float().numpy(), load_run_folder(second)[0]["states"],
                               rtol=2e-3, atol=1e-6)
    data.load_group(0)

    torch.manual_seed(0)
    model = DeepONetWindow([16], [8], 4, N, RANGES)
    messages = []
    settings = TrainingSettings(steps=25, batch_size=16, warmup_steps=5, validation_every=5)
    train_window_deeponet(model, data, settings, tmp_path_factory.mktemp("m") / "network.pt", log=messages.append)
    assert sum("training folder" in m for m in messages) == 2 and data.group == 0     # switched at steps 10 and 20


def test_coarse_point_index_keeps_inlets_and_outlets():
    """Every second node of 4: points 0 (inlet), 2, 4 (outlet) of every stage and field, in the stored layout."""
    index = coarse_point_index(4, 2)
    assert len(index) == 16 * 3
    np.testing.assert_array_equal(index[:6], [0, 2, 4, 5, 7, 9])                  # stage 1: field 0, field 1
    np.testing.assert_array_equal(coarse_point_index(4, 1), np.arange(16 * 5))    # stride 1: all points
    with pytest.raises(ValueError):
        coarse_point_index(5, 2)


def test_window_data_on_a_coarser_grid(tmp_path_factory):
    """node_stride = 2: every second node is kept at loading (training, validation and load_group), and
    nodes_per_stage is halved; a stride that does not divide the nodes is rejected."""
    directory = tmp_path_factory.mktemp("runs_coarse")
    small = replace(SMALL, n_nodes_per_stage=4)
    train = generate("train", replace(small, n_trajectories=2, seed=44), directory, log=_quiet)
    second = generate("train_b", replace(small, n_trajectories=2, seed=55), directory, log=_quiet)
    validation = generate("validation", replace(small, n_trajectories=1, seed=66), directory, log=_quiet)
    data = WindowData([train, second], validation, node_stride=2, alternate_every=10)
    index = coarse_point_index(4, 2)
    assert data.nodes_per_stage == 2 and data.train_states.shape == (2, 61, 16 * 3)
    np.testing.assert_allclose(data.train_states.float().numpy(), load_run_folder(train)[0]["states"][..., index],
                               rtol=2e-3, atol=1e-6)
    np.testing.assert_allclose(data.validation_states.numpy(), load_run_folder(validation)[0]["states"][..., index],
                               rtol=1e-6)
    data.load_group(1)
    np.testing.assert_allclose(data.train_states.float().numpy(), load_run_folder(second)[0]["states"][..., index],
                               rtol=2e-3, atol=1e-6)
    with pytest.raises(ValueError):
        WindowData([train], validation, node_stride=3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_training_runs_kept_in_host_memory(data, folders):
    """training_device="cpu" with device="cuda": the training runs stay on the host, the windows
    and the validation runs are on the GPU, and the normalisation is that of the plain data."""
    split = WindowData([folders[0]], folders[1], device="cuda", training_device="cpu")
    assert split.train_states.device.type == "cpu" and split.validation_states.device.type == "cuda"
    profiles, signals = split.random_windows(8, torch.Generator().manual_seed(0))
    assert profiles.device.type == "cuda" and signals.device.type == "cuda" and profiles.dtype == torch.float32
    run, start = torch.tensor([2]), torch.tensor([7])
    np.testing.assert_array_equal(split.windows(split.train_states, split.train_signals, run, start)[0].cpu().numpy(),
                                  data.windows(data.train_states, data.train_signals, run, start)[0].numpy())
    for host, plain in zip(split.normalisation(), data.normalisation()):
        np.testing.assert_allclose(host.cpu().numpy(), plain.numpy(), rtol=1e-5)


# ----------------------------------------------------------------------------- training, evaluation, storage

def test_training_improves_and_keeps_the_best_checkpoint(data, tmp_path):
    model = _model(data)
    settings = TrainingSettings(steps=60, batch_size=32, learning_rate=3e-3, warmup_steps=5, validation_every=20)
    history = train_window_deeponet(model, data, settings, tmp_path / "network.pt", log=_quiet)
    assert history["step"] == [20, 40, 60]
    assert history["validation_window"][-1] < history["validation_window"][0]
    assert (tmp_path / "network.pt").exists()


def test_restarted_prediction_and_errors(data):
    """Every 30 s window starts from the TRUE profile at its start (no chaining)."""
    model = _model(data)
    true, signals = data.validation_states, data.validation_signals
    predicted = restarted_prediction(model, true, signals)
    assert predicted.shape == true.shape
    np.testing.assert_allclose(predicted[:, 0], true[:, 0])                          # starts with the true profile
    np.testing.assert_allclose(predicted[:, 1:31], model(true[:, 0], signals[:, :30])[:, 1:].detach(), rtol=1e-6)
    np.testing.assert_allclose(predicted[:, 31:61], model(true[:, 30], signals[:, 30:60])[:, 1:].detach(),
                               rtol=1e-6)                                            # restarted at 30 s
    with pytest.raises(ValueError):
        restarted_prediction(model, true, signals[:, :45])
    rmse, over_time = restarted_errors(model, true, signals)
    assert rmse.shape == (8,) and over_time.shape == (61,) and over_time[0] == 0.0


def test_save_load_and_name(data, tmp_path):
    model = _model(data)
    save_model(tmp_path, model, {"note": "test"})
    loaded = load_model(tmp_path)
    profile, signals = data.windows(data.train_states, data.train_signals, torch.tensor([0]), torch.tensor([0]))
    np.testing.assert_allclose(loaded(profile[:, 0], signals).detach(), model(profile[:, 0], signals).detach())
    settings = TrainingSettings(steps=50_000)
    assert model_name([109, 109], [109, 109], 50, 100, settings, "n100-train+extra+pressure") == \
        "deeponet_win30s_in202_out202_h2x109_p50_gelu_steps50k_bs512_lr0.002_seed0_n100-train+extra+pressure"
    assert model_name([200, 100], [64, 64], 80, 100, settings, "x", activation="silu") == \
        "deeponet_win30s_in202_out202_b200-100_t2x64_p80_silu_steps50k_bs512_lr0.002_seed0_x"
    assert loaded.branch_layers == [16, 16] and loaded.trunk_layers == [12]


def test_activations(data):
    """SiLU and tanh networks run."""
    for activation in ("silu", "tanh"):
        model = DeepONetWindow([16], [16], 8, N, RANGES, activation=activation)
        profile, signals = data.windows(data.train_states, data.train_signals, torch.tensor([0]), torch.tensor([0]))
        assert torch.isfinite(model(profile[:, 0], signals)).all()


def test_downsampled_branch_input(data, tmp_path):
    """branch_points_per_stage = k: the branch sees every (n / k)-th point of each stage from the inlet,
    the outputs stay on the full grid; storage and name (in<2 k>)."""
    from _deepO_window_lib import branch_point_index
    assert branch_point_index(100, 50)[:3].tolist() == [0, 2, 4] and len(branch_point_index(100, 50)) == 16 * 50
    assert branch_point_index(100, 50)[50] == 101                                # stage 1, field 2: its inlet
    assert branch_point_index(100, 50)[8 * 50] == 8 * 101                        # stage 2, field 1: its inlet
    with pytest.raises(ValueError):
        branch_point_index(100, 30)

    torch.manual_seed(0)
    model = DeepONetWindow([16, 16], [12, 12], 4, N, RANGES, activation="silu", branch_points_per_stage=N)
    model.set_normalisation(*data.normalisation())
    assert model.branch[0].in_features == 16 * N + 30 * 5                         # points 0 .. 4, not point 5
    profiles, signals = data.windows(data.train_states, data.train_signals, torch.tensor([0, 2]), torch.tensor([0, 9]))
    start = profiles[:, 0]
    assert model(start, signals).shape == (2, 31, 16 * (N + 1))                 # targets: the full grid
    changed = start.clone()
    changed[:, N::N + 1] += 5.0                                                   # the last point of every stage and field
    torch.testing.assert_close(model(changed, signals), model(start, signals))   # not seen by the branch

    save_model(tmp_path, model, {})
    loaded = load_model(tmp_path)
    assert loaded.branch_points_per_stage == N
    torch.testing.assert_close(loaded(start, signals), model(start, signals))
    assert model_name([16], [12], 4, 100, TrainingSettings(), "x", branch_points_per_stage=50).startswith(
        "deeponet_win30s_in100_out202_")


def test_chained_one_second_model(data):
    """ChainedWindow applies the 1 s NARX 30 times, each prediction the next start profile."""
    from _narx_window_lib import NarxStep
    torch.manual_seed(0)
    step = NarxStep([16, 16], data.nodes_per_stage, RANGES)
    step.set_normalisation(*data.normalisation())
    chained = ChainedWindow(step)
    profile, signals = data.validation_states[:2, 0], data.validation_signals[:2, :30]
    with torch.no_grad():
        predicted = chained(profile, signals)
        assert predicted.shape == (2, 31, profile.shape[1])
        np.testing.assert_allclose(predicted[:, 0], profile)
        manual = profile
        for second in range(30):
            manual = step.predict_end(manual, signals[:, second:second + 1])
            np.testing.assert_allclose(predicted[:, second + 1], manual, rtol=1e-6)
    with pytest.raises(ValueError):
        ChainedWindow(_model(data))                                                       # not a 1 s model
