"""One-second NARX network: the benchmark model of the window DeepONet.

A simple feed-forward network that maps the start profile on the SAME downsampled grid the
window DeepONet's branch sees (every (n / k)-th point per stage from the stage inlet,
_deepO_window_lib.branch_point_index) and the 5 signals of one second to the WHOLE stored profile
one second later, with about the same number of parameters as the window DeepONet:

    x(t + 1 s) = mu + sigma * MLP( (x(t)[branch points] - mu) / sigma ,  s(w(t)) )        (16 (n + 1),)

    x        the stored profile: 8 fields x 2 stages x (n + 1) points ([stage][field][point],
             point 0 the stage inlet), as in data_generation_parallel
    w(t)     [F_EtOH, F_H2O, T_in, P_in, Pe_scale] of that second, s(w) scaled from its range to [-1, 1]
    mu, sigma  mean and standard deviation per field, from the training data

Chained, it predicts any horizon (the MPC chains it 6 times per 6 s input move). NarxStep has the
interface of a one-second _deepO_window_lib.DeepONetWindow (forward over a "window" of 1 s,
predict_end, window_seconds = 1, scaled_squared_error, set_normalisation, n_parameters), so the
window training (train_window_deeponet on WindowData with window_seconds = 1) and the chained
evaluation (ChainedWindow) are used unchanged. Loss: the mean of ((x_pred - x_true) / Delta_f)^2,
Delta_f the RMS change of field f over one second.

Classes and functions
    NarxStep, narx_model_name, save_model, load_model
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from _deepO_window_lib import NETWORK_SIGNALS, _layers_tag, _mlp, _per_value, branch_point_index
from _physical_model import N_FIELDS

__all__ = ["NarxStep", "narx_model_name", "save_model", "load_model"]


class NarxStep(nn.Module):
    """x(t + 1 s) from x(t) on the downsampled grid and the signals of that second (module docstring).

    hidden_layers            widths of the hidden layers, e.g. [247, 247]
    nodes_per_stage          model nodes n per stage of the data (profiles have n + 1 points per stage)
    signal_ranges            (5, 2) range of each network signal, for the scaling to [-1, 1]
    branch_points_per_stage  k input points per stage (every (n / k)-th from the inlet); None: all n + 1
    activation               "gelu", "silu" or "tanh"
    """

    window_seconds = 1

    def __init__(self, hidden_layers, nodes_per_stage, signal_ranges, branch_points_per_stage=None, activation="silu"):
        super().__init__()
        self.hidden_layers, self.activation = list(hidden_layers), activation
        self.nodes_per_stage, self.branch_points_per_stage = nodes_per_stage, branch_points_per_stage
        index = branch_point_index(nodes_per_stage, branch_points_per_stage)
        self.register_buffer("input_index", torch.as_tensor(index), persistent=False)
        self.n_values = 2 * N_FIELDS * (nodes_per_stage + 1)
        self.mlp = _mlp(len(index) + len(NETWORK_SIGNALS), self.hidden_layers, self.n_values, activation)

        ranges = torch.as_tensor(np.asarray(signal_ranges, float), dtype=torch.float32)
        self.register_buffer("signal_low", ranges[:, 0].clone())
        self.register_buffer("signal_high", ranges[:, 1].clone())
        self.register_buffer("field_mean", torch.zeros(N_FIELDS))
        self.register_buffer("field_std", torch.ones(N_FIELDS))
        self.register_buffer("field_change_scale", torch.ones(N_FIELDS))          # Delta_f of the loss (1 s)

    def set_normalisation(self, field_mean, field_std, field_change_scale):
        self.field_mean.copy_(field_mean)
        self.field_std.copy_(field_std)
        self.field_change_scale.copy_(field_change_scale)

    def predict_end(self, profile, signals):
        """profile (B, 16 (n + 1)), signals (B, 1, 5) -> the profile one second later (B, 16 (n + 1))."""
        n = self.nodes_per_stage
        mean, std = _per_value(self.field_mean, n), _per_value(self.field_std, n)
        scaled_profile = ((profile - mean) / std)[:, self.input_index]
        scaled_signals = 2 * (signals[:, 0] - self.signal_low) / (self.signal_high - self.signal_low) - 1
        return mean + std * self.mlp(torch.cat([scaled_profile, scaled_signals], dim=1))

    def forward(self, profile, signals):
        """The "window" of one second, as DeepONetWindow: (B, 2, 16 (n + 1)) = [start profile, prediction]."""
        return torch.stack([profile, self.predict_end(profile, signals)], dim=1)

    def scaled_squared_error(self, prediction, target):
        """Mean of ((prediction - target) / Delta_f)^2 over all leading dimensions, fields and points."""
        scale = _per_value(self.field_change_scale, self.nodes_per_stage)
        return (((prediction - target) / scale) ** 2).mean()

    def n_parameters(self):
        return sum(p.numel() for p in self.parameters())


def narx_model_name(hidden_layers, nodes_per_stage, settings, data_tag, branch_points_per_stage=None,
                    activation="silu"):
    """E.g. narx_1s_in50_out202_h2x247_silu_steps200k_bs512_lr0.002_seed0_n100-moves6s-40000"""
    points = 2 * (nodes_per_stage + 1)
    points_in = points if branch_points_per_stage is None else 2 * branch_points_per_stage
    return (f"narx_1s_in{points_in}_out{points}_h{_layers_tag(hidden_layers)}_{activation}"
            f"_steps{settings.steps // 1000}k_bs{settings.batch_size}_lr{settings.learning_rate:g}"
            f"_seed{settings.seed}_{data_tag}")


def save_model(folder, model, description):
    """models/<name>/: network.pt (weights and buffers) and network.json (everything to rebuild it)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "network.pt")
    architecture = {"type": "NarxStep", "hidden_layers": model.hidden_layers, "activation": model.activation,
                    "nodes_per_stage": model.nodes_per_stage, "branch_points_per_stage": model.branch_points_per_stage,
                    "signal_ranges": torch.stack([model.signal_low, model.signal_high], 1).tolist(),
                    "network_signals": list(NETWORK_SIGNALS), "n_parameters": model.n_parameters()}
    (folder / "network.json").write_text(json.dumps({"architecture": architecture, **description}, indent=1))


def load_model(folder, device="cpu"):
    """The NarxStep stored in models/<name>/."""
    folder = Path(folder)
    a = json.loads((folder / "network.json").read_text())["architecture"]
    model = NarxStep(a["hidden_layers"], a["nodes_per_stage"], a["signal_ranges"], a["branch_points_per_stage"],
                     a["activation"])
    model.load_state_dict(torch.load(folder / "network.pt", map_location=device))
    return model.to(device).eval()
