"""PyTorch building blocks of the 30 s DeepONet: network, window data, training, evaluation, storage.

The DeepONet predicts a whole prediction window (30 s) in one evaluation, from the full reactor
profile at the start of the window and the whole signal trajectory of the window (one value per
second, whether it changed or not), at any time within the window and any position along the
reactor:

    x_f(tau, xi) = mu_f + sigma_f * ( sum_{k=1}^{p} b_fk phi_k(tau, xi) / sqrt(p) + c_f )

    branch   b = MLP_b( (x_0 - mu) / sigma ,  s(w_0), ..., s(w_29) )    (8 p,)  one set of p
             coefficients per field f
    trunk    phi = MLP_t(tau, xi)                                       (p,)    basis functions,
             shared by all fields
    c_f      a trainable bias per field
    tau      time within the window divided by its length (30 s), in [0, 1]
    xi       axial coordinate: stage 1 maps to [0, 0.5], stage 2 to [0.5, 1]; point j of a stage
             (j = 0 the stage inlet, j = 1 .. n the model nodes) sits at xi = j / (2 n) in stage 1
             and 0.5 + j / (2 n) in stage 2 (the stage-2 inlet is the same place as the stage-1
             outlet, xi = 0.5, and has the same value)

    x_0        the full profile at the start of the window: 8 fields x 2 stages x (n + 1) points,
               the layout of data_generation_parallel ([stage][field][point], point 0 the inlet)
    w_s        [F_EtOH, F_H2O, T_in, P_in, Pe_scale] of second s of the window (s = 0 .. 29)
    s(w)       each signal scaled linearly from its range to [-1, 1]
    mu, sigma  mean and standard deviation of each field (8 values), from the training data
    MLP        fully connected (feed-forward) layers with one activation (GELU, SiLU or tanh);
               branch and trunk have their own number and widths of hidden layers

Downsampled branch input (branch_points_per_stage = k): the branch sees only k points per stage of
the start profile, every (n / k)-th point starting at the stage inlet (n = 100, k = 25: points 0, 4,
..., 96 of both stages). Trunk and targets stay on the full grid.

Targets: all 2 (n + 1) points (the nodes and both stage inlets, equally weighted) at the 31
stored instants of the window (every 1 s, tau = 0, 1/30, ..., 1). The stage-1 inlet is the feed
of the second that ends at that instant (as stored by data_generation_parallel), so it follows
from the signals in the branch. Loss: the mean over the batch, the instants, the fields and the
points of

    ( (x_pred - x_true) / Delta_f )^2,     Delta_f = RMS change of field f over one window (30 s)

Windows: any start second of any run (uniform, overlapping), from the long runs of
data_generation_parallel. The training runs are kept in float16 in host memory, one training folder
at a time (WindowData.alternate_every); every batch is copied to the GPU and converted to float32.
The validation runs are kept in float32.

Training: AdamW, linear warm-up, cosine decay, gradient clipping; the checkpoint with the lowest
validation score (window loss on the validation windows starting every 10 s) is kept.

Evaluation over whole runs: every 30 s window is predicted from the TRUE profile at its start
(restarted_prediction, open loop; the MPC gets a new state every time, so the 30 s horizon is the
relevant span); no chaining over the run.

The one-second NARX (_narx_window_lib.NarxStep) uses the data, training and evaluation of this
module with windows of 1 s; ChainedWindow applies it 30 times (each prediction the next start
profile) so that it is evaluated like a 30 s window model.

Classes and functions
    axial_coordinates, trunk_coordinates, to_fields, branch_point_index, coarse_point_index,
    DeepONetWindow, ChainedWindow, WindowData, TrainingSettings, train_window_deeponet,
    validation_score, restarted_prediction, restarted_errors, model_name, save_model, load_model
"""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from _physical_model import N_FIELDS
from data_generation_parallel import load_run_folder

__all__ = ["NETWORK_SIGNALS", "axial_coordinates", "trunk_coordinates", "to_fields", "branch_point_index", "coarse_point_index", "DeepONetWindow", "ChainedWindow", "WindowData", "TrainingSettings", "train_window_deeponet", "validation_score", "restarted_prediction", "restarted_errors", "model_name", "save_model", "load_model"]


# The network's signals, by their column in the data sets' `signals`
# ([F_EtOH, F_H2O, T_in, P_in, k_scale, Pe_scale]). k_scale is left out: it is 1 in all data.
NETWORK_SIGNALS = ("F_EtOH", "F_H2O", "T_in", "P_in", "Pe_scale")
NETWORK_SIGNAL_COLUMNS = (0, 1, 2, 3, 5)


@dataclass
class TrainingSettings:
    """Settings of train_window_deeponet (the DeepONet and the NARX)."""

    steps: int = 150_000
    batch_size: int = 512
    learning_rate: float = 2e-3
    weight_decay: float = 1e-6
    warmup_steps: int = 500                       # linear increase of the learning rate
    final_learning_rate_fraction: float = 0.01    # cosine decay to this fraction of the learning rate
    gradient_clip_norm: float = 1.0
    validation_every: int = 500                   # steps between validations (and checkpoints)
    seed: int = 0


# =========================================================================== constants

WINDOW_SECONDS = 30                       # length of a prediction window; data stored every 1 s
VALIDATION_START_EVERY_S = 10             # validation windows start at 0, 10, 20, ... s of each run


# =========================================================================== coordinates and layout

def axial_coordinates(nodes_per_stage):
    """xi of the 2 (n + 1) points of a profile (stage 1, then stage 2; point 0 the stage inlet), (2 (n + 1),)."""
    within_stage = np.arange(nodes_per_stage + 1) / nodes_per_stage              # j / n, j = 0 .. n
    return np.concatenate([within_stage, 1 + within_stage]) / 2


def trunk_coordinates(nodes_per_stage, window_seconds=WINDOW_SECONDS):
    """(tau, xi) at the window_seconds + 1 stored instants of a window and all points, (S, 2 (n + 1), 2)."""
    tau = torch.arange(window_seconds + 1, dtype=torch.float32) / window_seconds
    xi = torch.as_tensor(axial_coordinates(nodes_per_stage), dtype=torch.float32)
    tau_grid, xi_grid = torch.meshgrid(tau, xi, indexing="ij")
    return torch.stack([tau_grid, xi_grid], dim=-1)


def to_fields(profiles, nodes_per_stage):
    """Profiles (..., 16 (n + 1)) in the stored layout -> (..., 8, 2 (n + 1)) along the whole reactor."""
    profiles = np.asarray(profiles)
    lead = profiles.shape[:-1]
    by_stage = profiles.reshape(*lead, 2, N_FIELDS, nodes_per_stage + 1)
    return np.swapaxes(by_stage, -3, -2).reshape(*lead, N_FIELDS, 2 * (nodes_per_stage + 1))


def _per_value(per_field, nodes_per_stage):
    """A value per field (8,) expanded to the stored layout (16 (n + 1),)."""
    return per_field.repeat_interleave(nodes_per_stage + 1).repeat(2)


ACTIVATIONS = {"gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}


def _mlp(n_input, hidden_layers, n_output, activation="gelu"):
    """Fully connected layers with the activation between them, linear output."""
    layers, width = [], n_input
    for hidden_width in hidden_layers:
        layers += [nn.Linear(width, hidden_width), ACTIVATIONS[activation]()]
        width = hidden_width
    layers.append(nn.Linear(width, n_output))
    return nn.Sequential(*layers)


# =========================================================================== network

def branch_point_index(nodes_per_stage, points_per_stage=None):
    """Indices into a stored profile (16 (n + 1),) of the values the branch sees: for every stage and
    field the points 0, n / k, 2 n / k, ... (k = points_per_stage; point 0 the stage inlet); all
    points for None. ValueError if k does not divide n."""
    n = nodes_per_stage
    if points_per_stage is None:
        return np.arange(2 * N_FIELDS * (n + 1))
    if n % points_per_stage:
        raise ValueError(f"{points_per_stage} branch points per stage do not divide {n} nodes per stage")
    points = np.arange(0, n, n // points_per_stage)                               # 0, n / k, ..., n - n / k
    return (np.arange(2 * N_FIELDS)[:, None] * (n + 1) + points).ravel()          # [stage][field][point]


def coarse_point_index(nodes_per_stage, node_stride=1):
    """Indices into a stored profile (16 (n + 1),) of the profile on a coarser grid with every
    `node_stride`-th node (the coarse-grid NARX): for every stage and field the points 0 (the
    stage inlet), s, 2 s, ..., n, so the stage outlet (node n) is kept. The result is a stored
    profile with n / s nodes per stage (16 (n / s + 1),). ValueError if s does not divide n."""
    n = nodes_per_stage
    if n % node_stride:
        raise ValueError(f"a node stride of {node_stride} does not divide {n} nodes per stage")
    points = np.arange(0, n + 1, node_stride)                                     # 0, s, ..., n
    return (np.arange(2 * N_FIELDS)[:, None] * (n + 1) + points).ravel()          # [stage][field][point]


class DeepONetWindow(nn.Module):
    """x_f(tau, xi) over a whole window, see the module docstring.

    branch_layers     widths of the hidden layers of the branch, e.g. [200, 200, 200]
    trunk_layers      widths of the hidden layers of the trunk, e.g. [128, 128]
    basis_size        number of basis functions p
    nodes_per_stage   model nodes n per stage of the data (profiles have n + 1 points per stage)
    signal_ranges     (5, 2) lower and upper end of each network signal, for the scaling to [-1, 1]
    window_seconds    length of the window in stored steps (1 s): signals in the branch and output instants
    activation        "gelu", "silu" or "tanh" (all hidden layers of branch and trunk)
    branch_points_per_stage  k: the branch sees only k points per stage of the start profile (every
                      (n / k)-th from the stage inlet); None: all n + 1 (module docstring)

    The normalisation buffers (field_mean, field_std, field_change_scale) are set from the
    training data with `set_normalisation`. Buffers are stored with the weights.
    """

    def __init__(self, branch_layers, trunk_layers, basis_size, nodes_per_stage, signal_ranges,
                 window_seconds=WINDOW_SECONDS, activation="gelu", branch_points_per_stage=None):
        super().__init__()
        self.branch_points_per_stage = branch_points_per_stage
        self.branch_layers, self.trunk_layers = list(branch_layers), list(trunk_layers)
        self.basis_size, self.activation = basis_size, activation
        self.nodes_per_stage, self.window_seconds = nodes_per_stage, window_seconds
        self.n_values = 2 * N_FIELDS * (nodes_per_stage + 1)                      # one stored profile

        index = branch_point_index(nodes_per_stage, branch_points_per_stage)    # profile values in the branch
        self.register_buffer("branch_index", torch.as_tensor(index), persistent=False)
        self.branch = _mlp(len(index) + window_seconds * len(NETWORK_SIGNALS), self.branch_layers,
                           N_FIELDS * basis_size, activation)
        self.trunk = _mlp(2, self.trunk_layers, basis_size, activation)             # phi(tau, xi)
        self.field_bias = nn.Parameter(torch.zeros(N_FIELDS))                     # c_f

        ranges = torch.as_tensor(np.asarray(signal_ranges, float), dtype=torch.float32)
        self.register_buffer("signal_low", ranges[:, 0].clone())
        self.register_buffer("signal_high", ranges[:, 1].clone())
        self.register_buffer("coordinates", trunk_coordinates(nodes_per_stage, window_seconds))   # (S, 2 (n+1), 2)
        self.register_buffer("field_mean", torch.zeros(N_FIELDS))
        self.register_buffer("field_std", torch.ones(N_FIELDS))
        self.register_buffer("field_change_scale", torch.ones(N_FIELDS))          # Delta_f of the loss

    def set_normalisation(self, field_mean, field_std, field_change_scale):
        self.field_mean.copy_(field_mean)
        self.field_std.copy_(field_std)
        self.field_change_scale.copy_(field_change_scale)

    def branch_coefficients(self, profile, signals):
        """b (B, 8, p), already divided by sqrt(p); profile (B, 16 (n + 1)), signals (B, window, 5)."""
        n = self.nodes_per_stage
        scaled_profile = (profile - _per_value(self.field_mean, n)) / _per_value(self.field_std, n)
        if self.branch_points_per_stage is not None:
            scaled_profile = scaled_profile[:, self.branch_index]                 # the downsampled start profile
        scaled_signals = 2 * (signals - self.signal_low) / (self.signal_high - self.signal_low) - 1
        coefficients = self.branch(torch.cat([scaled_profile, scaled_signals.flatten(1)], dim=1))
        return coefficients.view(-1, N_FIELDS, self.basis_size) / math.sqrt(self.basis_size)

    def expansion(self, coefficients, coordinates):
        """sum_k b_fk phi_k(tau, xi) at the coordinates (..., 2), (B, ..., 8)."""
        return torch.einsum("bfp,...p->b...f", coefficients, self.trunk(coordinates))

    def forward(self, profile, signals, coordinates=None):
        """profile (B, 16 (n + 1)), signals (B, window, 5) -> profiles (B, S, 16 (n + 1)) in the stored layout.

        coordinates (S, 2 (n + 1), 2): (tau, xi) of the outputs, ordered by instant and then along
        the reactor (stage 1, stage 2); default: the 31 stored instants on all points."""
        coordinates = self.coordinates if coordinates is None else coordinates
        coefficients = self.branch_coefficients(profile, signals)
        scaled = self.expansion(coefficients, coordinates).transpose(2, 3)              # (B, S, 8, 2 (n+1))
        profiles = self.field_mean[:, None] + self.field_std[:, None] * (scaled + self.field_bias[:, None])

        # (B, S, field, [stage, point]) -> stored layout (B, S, [stage, field, point])
        points = coordinates.shape[1] // 2
        batch, instants = profiles.shape[:2]
        return profiles.view(batch, instants, N_FIELDS, 2, points).transpose(2, 3).reshape(batch, instants, -1)

    def predict_at(self, profile, signals, coordinates):
        """The 8 fields at arbitrary points (tau, xi), coordinates (M, 2) -> (B, M, 8)."""
        coefficients = self.branch_coefficients(profile, signals)
        scaled = self.expansion(coefficients, coordinates)                        # (B, M, 8)
        return self.field_mean + self.field_std * (scaled + self.field_bias)

    def scaled_squared_error(self, prediction, target):
        """Mean of ((prediction - target) / Delta_f)^2 over all leading dimensions, fields and points."""
        scale = _per_value(self.field_change_scale, self.nodes_per_stage)
        return (((prediction - target) / scale) ** 2).mean()

    def n_parameters(self):
        return sum(p.numel() for p in self.parameters())


class ChainedWindow(nn.Module):
    """A one-second DeepONetWindow (window_seconds = 1) chained over `window_seconds` seconds: second j
    starts from the prediction of second j - 1 (the first from the given profile). Same interface as a
    window model (forward, nodes_per_stage, window_seconds) for the evaluation (restarted_errors)."""

    def __init__(self, step_model, window_seconds=WINDOW_SECONDS):
        super().__init__()
        if step_model.window_seconds != 1:
            raise ValueError(f"the chained model needs a 1 s model, not {step_model.window_seconds} s")
        self.step_model, self.window_seconds = step_model, window_seconds
        self.nodes_per_stage = step_model.nodes_per_stage

    def forward(self, profile, signals):
        """profile (B, 16 (n + 1)), signals (B, window, 5) -> profiles (B, window + 1, 16 (n + 1)), every second."""
        profiles = [profile]
        for second in range(signals.shape[1]):
            profiles.append(self.step_model.predict_end(profiles[-1], signals[:, second:second + 1]))
        return torch.stack(profiles, dim=1)


# =========================================================================== data

class WindowData:
    """Training and validation runs on the device, windows of `window_seconds` drawn from them.

    training_folders, validation_folder   run folders of data_generation_parallel (all runs done,
                                          stored every 1 s, the same grid)
    storage_dtype                          dtype of the training runs (float16: half the memory; the
                                          validation runs are kept in float32)
    training_device                        where the training runs are kept: None = `device`; "cpu" for
                                          data larger than the GPU memory (20,000 runs are
                                          58 GB in float16): each batch of windows is then gathered in
                                          host memory and copied to `device`
    alternate_every                        None: all training folders at once. A number of steps K: only
                                          ONE training folder is kept (the first at the start), and the
                                          training loop switches to the next folder every K steps
                                          (load_group; the folders must hold the same number of runs).
                                          For data larger than the host memory (3 x 20,000 runs in
                                          float16). The normalisation is
                                          taken from the first folder.
    node_stride                            1: the stored grid. s > 1: only every s-th node of each stage
                                          is kept at loading (coarse_point_index, with the stage inlets
                                          and outlets), so nodes_per_stage becomes n / s (s = 2: the
                                          coarse-grid NARX)

    Attributes (torch tensors)
        train_states (runs, 901, 16 (n + 1)) storage_dtype, train_signals (runs, 900, 5) float32, both
        on training_device; validation_states (float32), validation_signals on `device`;
        nodes_per_stage n, window_seconds; group (index of the training folder held, alternate_every)
    """

    def __init__(self, training_folders, validation_folder, device="cpu", storage_dtype=torch.float16,
                 window_seconds=WINDOW_SECONDS, runs_per_copy=100, training_device=None, alternate_every=None,
                 node_stride=1):
        self.device, self.window_seconds = torch.device(device), window_seconds
        self.node_stride, self._kept_points = node_stride, None           # the kept points: set in _load
        self.training_device = self.device if training_device is None else torch.device(training_device)
        self.nodes_per_stage = None
        self.training_folders, self.alternate_every, self.group = list(training_folders), alternate_every, 0
        self._runs_per_copy = runs_per_copy
        held = self.training_folders[:1] if alternate_every else self.training_folders
        self.train_states, self.train_signals = self._load(held, storage_dtype, runs_per_copy,
                                                           self.training_device)
        self.validation_states, self.validation_signals = self._load([validation_folder], torch.float32,
                                                                     runs_per_copy, self.device)

    def load_group(self, group):
        """Replace the training runs held by those of training folder `group` (alternate_every), copied
        in blocks into the same tensor (no second copy in memory)."""
        arrays, description = load_run_folder(self.training_folders[group])
        if len(arrays["states"]) != len(self.train_states) or not np.all(arrays["done"]):
            raise ValueError(f"{description['set']}: needs {len(self.train_states)} runs, all done")
        for block in range(0, len(self.train_states), self._runs_per_copy):
            values = np.array(arrays["states"][block:block + self._runs_per_copy])[..., self._kept_points]
            self.train_states[block:block + len(values)] = torch.as_tensor(values).to(self.training_device,
                                                                                      self.train_states.dtype)
        self.train_signals = torch.as_tensor(np.asarray(arrays["signals"][..., list(NETWORK_SIGNAL_COLUMNS)]),
                                             dtype=torch.float32, device=self.training_device)
        self.group = group

    def _load(self, folders, dtype, runs_per_copy, device):
        """All runs of `folders` in one tensor on `device`, copied in blocks of runs (little extra host memory)."""
        sets = [load_run_folder(folder) for folder in folders]
        for arrays, description in sets:
            if not np.all(arrays["done"]):
                raise ValueError(f"{description['set']}: not all runs are done")
            n = description["generator_settings"]["n_nodes_per_stage"]
            if self.nodes_per_stage not in (None, n // self.node_stride):
                raise ValueError(f"{description['set']}: {n} nodes per stage, expected "
                                 f"{self.nodes_per_stage * self.node_stride}")
            self._kept_points = coarse_point_index(n, self.node_stride)          # all points for a stride of 1
            self.nodes_per_stage = n // self.node_stride
            if not np.isclose(description["generator_settings"]["sampling_time_min"], 1 / 60):
                raise ValueError(f"{description['set']}: not stored every 1 s")

        n_runs = sum(len(arrays["states"]) for arrays, _ in sets)
        n_instants = sets[0][0]["states"].shape[1]
        states = torch.empty((n_runs, n_instants, len(self._kept_points)), dtype=dtype, device=device)
        signals, start = [], 0
        for arrays, _ in sets:
            for block in range(0, len(arrays["states"]), runs_per_copy):
                values = np.array(arrays["states"][block:block + runs_per_copy])[..., self._kept_points]
                states[start + block:start + block + len(values)] = torch.as_tensor(values).to(device, dtype)
            signals.append(arrays["signals"][..., list(NETWORK_SIGNAL_COLUMNS)])
            start += len(arrays["states"])
        return states, torch.as_tensor(np.concatenate(signals), dtype=torch.float32, device=device)

    def normalisation(self, every_nth_run=10, runs_per_block=100):
        """Per field: mean and standard deviation of the profiles, RMS change over one window (Delta_f),
        on `device`.

        From every 10th training run, all stored instants and all points; the change over a window
        is that between t and t + window for every start second t. Summed up in blocks of runs on
        `device` (float64 sums), so that the runs need not fit there all at once."""
        selected = self.train_states[::every_nth_run]
        sums = torch.zeros(3, N_FIELDS, dtype=torch.float64, device=self.device)   # x, x^2, change^2
        n_values = n_changes = 0
        for block in range(0, len(selected), runs_per_block):
            states = selected[block:block + runs_per_block].to(self.device).double()
            by_field = states.reshape(*states.shape[:2], 2, N_FIELDS, self.nodes_per_stage + 1)
            change = by_field[:, self.window_seconds:] - by_field[:, :-self.window_seconds]
            sums += torch.stack([by_field.sum(dim=(0, 1, 2, 4)), (by_field ** 2).sum(dim=(0, 1, 2, 4)),
                                 (change ** 2).sum(dim=(0, 1, 2, 4))])
            n_values += by_field.numel() // N_FIELDS
            n_changes += change.numel() // N_FIELDS
        mean = sums[0] / n_values
        std = ((sums[1] - n_values * mean ** 2) / (n_values - 1)).sqrt()             # unbiased, as torch.std
        return mean.float(), std.float(), (sums[2] / n_changes).sqrt().float()

    def windows(self, states, signals, run, start):
        """Stored profiles of the windows incl. their start (B, window + 1, 16 (n + 1)) float32, and
        their signals (B, window, 5), for run indices and start seconds (B,), on `device`. Gathered
        where `states` are kept (run and start must be there too), then copied to `device`."""
        offsets = torch.arange(self.window_seconds + 1, device=states.device)
        profiles = states[run[:, None], start[:, None] + offsets].to(self.device).float()
        return profiles, signals[run[:, None], start[:, None] + offsets[:-1]].to(self.device)

    def random_windows(self, batch_size, generator):
        """Windows of uniformly drawn training runs and start seconds (`generator` on training_device)."""
        n_runs, n_seconds = self.train_signals.shape[:2]
        run = torch.randint(0, n_runs, (batch_size,), device=self.training_device, generator=generator)
        start = torch.randint(0, n_seconds - self.window_seconds + 1, (batch_size,), device=self.training_device,
                              generator=generator)
        return self.windows(self.train_states, self.train_signals, run, start)

    def validation_windows(self, start_every=VALIDATION_START_EVERY_S):
        """(run, start) of the validation windows starting every `start_every` seconds of every run."""
        n_runs, n_seconds = self.validation_signals.shape[:2]
        starts = torch.arange(0, n_seconds - self.window_seconds + 1, start_every, device=self.device)
        run = torch.arange(n_runs, device=self.device).repeat_interleave(len(starts))
        return run, starts.repeat(n_runs)


# =========================================================================== training


def _window_loss(model, profiles, signals):
    """Loss of the predicted window: all stored instants (B, window + 1, values), start profile as input."""
    return model.scaled_squared_error(model(profiles[:, 0], signals), profiles)


@torch.no_grad()
def validation_score(model, data, batch_size=512):
    """Window loss over the validation windows (all instants) and its part at the end of the windows."""
    model.eval()
    run, start = data.validation_windows()
    window_sum, end_sum = 0.0, 0.0
    for first in range(0, len(run), batch_size):
        profiles, signals = data.windows(data.validation_states, data.validation_signals,
                                         run[first:first + batch_size], start[first:first + batch_size])
        prediction = model(profiles[:, 0], signals)
        window_sum += float(model.scaled_squared_error(prediction, profiles)) * len(profiles)
        end_sum += float(model.scaled_squared_error(prediction[:, -1], profiles[:, -1])) * len(profiles)
    return window_sum / len(run), end_sum / len(run)


def train_window_deeponet(model, data, settings, checkpoint_path, log=print):
    """Train `model` on `data` (see the module docstring) with `settings` (TrainingSettings).

    Writes the best checkpoint to `checkpoint_path`, loads it into `model` at the end and
    returns the training history (dict of lists, one entry per validation)."""
    device = data.device
    # the initial weights are drawn when the network is built: the training script seeds torch
    # with settings.seed before it builds the network; here the window sampling is seeded
    torch.manual_seed(settings.seed)
    generator = torch.Generator(device=data.training_device).manual_seed(settings.seed)
    model.set_normalisation(*[value.to(device) for value in data.normalisation()])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)

    # learning rate = settings.learning_rate * factor(step): a linear warm-up over the first
    # warmup_steps, multiplied by a cosine decay from 1 to final_learning_rate_fraction
    def learning_rate_factor(step):
        warmup = min(1.0, (step + 1) / settings.warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * min(step, settings.steps) / settings.steps))
        return warmup * (settings.final_learning_rate_fraction + (1 - settings.final_learning_rate_fraction) * cosine)

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    history = {"step": [], "train_loss": [], "validation_window": [], "validation_end_of_window": [], "time_s": []}
    best, running_loss, start_time = math.inf, 0.0, time.time()

    for step in range(1, settings.steps + 1):
        model.train()
        profiles, signals = data.random_windows(settings.batch_size, generator)
        loss = _window_loss(model, profiles, signals)

        # gradient step, with the gradient norm limited to avoid rare very large updates
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip_norm)
        optimizer.step()
        schedule.step()
        running_loss += loss.item()

        # data larger than the host memory: switch to the next training folder every alternate_every steps
        alternate_every = getattr(data, "alternate_every", None)
        if alternate_every and step % alternate_every == 0 and step < settings.steps:
            switch_start = time.time()
            data.load_group((data.group + 1) % len(data.training_folders))
            log(f"  step {step:7d}  training folder {data.group} loaded ({time.time() - switch_start:.0f} s)")

        # validation, history, and the checkpoint with the best validation score so far
        if step % settings.validation_every == 0 or step == settings.steps:
            n_steps = settings.validation_every if step % settings.validation_every == 0 else step % settings.validation_every
            window, end_of_window = validation_score(model, data)
            for key, value in zip(history, (step, running_loss / n_steps, window, end_of_window,
                                            time.time() - start_time)):
                history[key].append(value)
            running_loss = 0.0

            if window < best:
                best = window
                torch.save(model.state_dict(), checkpoint_path)

            if step % (10 * settings.validation_every) == 0 or step == settings.steps:
                log(f"  step {step:7d}  train {history['train_loss'][-1]:.3e}  validation window {window:.3e}"
                    f"  end of window {end_of_window:.3e}  {time.time() - start_time:.0f} s")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return history


# =========================================================================== evaluation


@torch.no_grad()
def restarted_prediction(model, true_profiles, signals):
    """Predict a whole run window by window, every window from the TRUE profile at its start (as the
    MPC with a new state every 30 s; no chaining over the run).

    true_profiles (B, K + 1, values), signals (B, K, 5), K a multiple of the window length.
    Returns (B, K + 1, values) every second: the true initial profile, then the predictions of
    every window at its instants 1 .. window (the last one: the end of the 30 s horizon)."""
    model.eval()
    window = model.window_seconds
    if signals.shape[1] % window:
        raise ValueError(f"{signals.shape[1]} seconds of signals is no multiple of the window ({window} s)")
    profiles = [true_profiles[:, :1]]
    for first in range(0, signals.shape[1], window):
        predicted = model(true_profiles[:, first], signals[:, first:first + window])   # (B, window + 1, values)
        profiles.append(predicted[:, 1:])
    return torch.cat(profiles, dim=1)


def restarted_errors(model, states, signals, batch_size=10):
    """Errors of the restarted prediction (restarted_prediction) over whole runs, on all points.

    Returns the RMSE per field (8,) over all runs, predicted instants (not the true start) and
    points, and the temperature RMSE at every stored instant (K + 1,; 0 at t = 0)."""
    nodes = model.nodes_per_stage
    squared, temperature = 0.0, 0.0
    for first in range(0, len(states), batch_size):
        true = states[first:first + batch_size]
        prediction = restarted_prediction(model, true, signals[first:first + batch_size])
        error = to_fields((prediction - true).cpu().numpy(), nodes)               # (B, K + 1, 8, points)
        squared = squared + (error[:, 1:] ** 2).sum(axis=(0, 1, 3))
        temperature = temperature + (error[:, :, 7] ** 2).sum(axis=(0, 2))
    n_predicted, n_points = states.shape[1] - 1, 2 * (nodes + 1)
    return np.sqrt(squared / (len(states) * n_predicted * n_points)), np.sqrt(temperature / (len(states) * n_points))


# =========================================================================== storage

def _layers_tag(hidden_layers):
    """3x200 for equal widths, 200-100-50 otherwise."""
    if len(set(hidden_layers)) == 1:
        return f"{len(hidden_layers)}x{hidden_layers[0]}"
    return "-".join(map(str, hidden_layers))


def model_name(branch_layers, trunk_layers, basis_size, nodes_per_stage, settings, data_tag,
               window_seconds=WINDOW_SECONDS, activation="gelu", branch_points_per_stage=None):
    """Descriptive name: window, grid, layers (h<..> if branch and trunk are equal, else b<..>_t<..>),
    basis, activation, training, data. E.g.
    deeponet_win30s_in202_out202_b3x200_t2x128_p100_gelu_steps100k_bs512_lr0.002_seed0_n100-train+extra+pressure"""
    if list(branch_layers) == list(trunk_layers):
        layers = f"h{_layers_tag(branch_layers)}"                            # e.g. h3x200 (as before)
    else:
        layers = f"b{_layers_tag(branch_layers)}_t{_layers_tag(trunk_layers)}"
    points = 2 * (nodes_per_stage + 1)
    points_in = points if branch_points_per_stage is None else 2 * branch_points_per_stage   # e.g. in100
    weight_decay = (f"_wd{settings.weight_decay:g}"                        # e.g. _wd0, only if not the default
                    if settings.weight_decay != TrainingSettings().weight_decay else "")
    return (f"deeponet_win{window_seconds}s_in{points_in}_out{points}_{layers}_p{basis_size}_{activation}"
            f"_steps{settings.steps // 1000}k_bs{settings.batch_size}_lr{settings.learning_rate:g}{weight_decay}"
            f"_seed{settings.seed}_{data_tag}")


def save_model(folder, model, description):
    """models/<name>/: network.pt (weights and buffers) and network.json (everything to rebuild it)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "network.pt")
    architecture = {"type": type(model).__name__,                         # DeepONetWindow
                    "branch_layers": model.branch_layers,
                    "trunk_layers": model.trunk_layers,
                    "activation": model.activation,
                    "branch_points_per_stage": getattr(model, "branch_points_per_stage", None),
                    "basis_size": model.basis_size,
                    "nodes_per_stage": model.nodes_per_stage,
                    "window_seconds": model.window_seconds,
                    "signal_ranges": torch.stack([model.signal_low, model.signal_high], 1).tolist(),
                    "network_signals": list(NETWORK_SIGNALS),
                    "n_parameters": model.n_parameters()}
    (folder / "network.json").write_text(json.dumps({"architecture": architecture, **description}, indent=1))


def load_model(folder, device="cpu"):
    """The DeepONetWindow stored in models/<name>/."""
    folder = Path(folder)
    architecture = json.loads((folder / "network.json").read_text())["architecture"]
    model = DeepONetWindow(architecture["branch_layers"], architecture["trunk_layers"], architecture["basis_size"],
                           architecture["nodes_per_stage"], architecture["signal_ranges"],
                           architecture["window_seconds"], architecture["activation"],
                           architecture.get("branch_points_per_stage"))
    model.load_state_dict(torch.load(folder / "network.pt", map_location=device))
    return model.to(device).eval()


# =========================================================================== plots


