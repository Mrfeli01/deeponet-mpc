"""Train one 30 s DeepONet (_deepO_window_lib.py) on the 200-point data in train_data/.

The data are the runs of data_generation_parallel.py with input moves every 6 s: three training folders
of 20,000 runs (58 GB each in float16), held in host memory one at a time; each batch of windows is
copied to the GPU.

The network predicts a whole 30 s window in one evaluation from the full profile at its start.
All hyperparameters of the network and of the training
are at the top of this file. The trained network is stored in models/<descriptive name>/ with

    network.pt, network.json        weights, and everything needed to rebuild the network
    history.json                    training loss and validation scores over the steps
    evaluation.json                 the number of parameters and the RMSE per field over all validation runs,
                                    every 30 s window predicted (open loop) from the true profile at its start
                                    (the temperature RMSE of Table 1 of the paper)

Uses CUDA if available; the training runs are kept in host memory (TRAINING_DEVICE, about 58 GB).

    uv run python deepO_window_training.py
"""

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from _deepO_window_lib import (DeepONetWindow, TrainingSettings, WindowData, model_name, restarted_errors, save_model,
                               train_window_deeponet)
from _physical_model import FIELD_NAMES

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"


# =========================================================================== network hyperparameters

BRANCH_LAYERS = [400, 400]                # widths of the hidden layers of the branch
TRUNK_LAYERS = [120, 120]                 # widths of the hidden layers of the trunk
BASIS_SIZE = 50                           # basis functions p
ACTIVATION = "silu"                       # of all hidden layers: "gelu", "silu" or "tanh" (SiLU slightly best)
WINDOW_SECONDS = 30                       # prediction window: 30 signals in the branch, 31 output instants
BRANCH_POINTS_PER_STAGE = 25              # start-profile points per stage in the branch (every 4th from the stage
                                          # inlet; None: all 101); the targets are always all points

# ranges for scaling the signals [F_EtOH, F_H2O, T_in, P_in, Pe_scale] to [-1, 1]: those of the data generator
SIGNAL_RANGES = [(0.0018, 0.0024), (0.0085, 0.0112), (760.0, 910.0), (3.5, 8.5), (0.5, 1.0)]


# =========================================================================== training hyperparameters

TRAINING = TrainingSettings(
    steps=300_000,                        # training steps (batches)
    batch_size=512,                       # windows per batch
    learning_rate=2e-3,
    weight_decay=1e-6,
    warmup_steps=500,
    final_learning_rate_fraction=0.01,
    gradient_clip_norm=1.0,
    validation_every=500,
    seed=0,
)
STORAGE_DTYPE = torch.float16             # training runs in half precision (validation in float32)
TRAINING_DEVICE = "cpu"                   # where the training runs are kept: 58 GB do not fit on the 24 GB GPU


# =========================================================================== data

TRAINING_FOLDERS = ["train_n100_20000traj_15min_Ts1s_k1-1_Pe0.5-1_moves6s_p0.5_max30_seed900000",
                    "train2_n100_20000traj_15min_Ts1s_k1-1_Pe0.5-1_moves6s_p0.5_max30_seed920000",
                    "train3_n100_20000traj_15min_Ts1s_k1-1_Pe0.5-1_moves6s_p0.5_max30_seed960000"]
VALIDATION_FOLDER = "validation_n100_30traj_15min_Ts1s_k1-1_Pe0.5-1_moves6s_p0.5_max30_seed940000"
DATA_TAG = "n100-moves6s-60000"           # short name of the training data in the model name
ALTERNATE_EVERY = 10_000                  # the training folders do not fit in the host memory together: one is
                                          # held at a time, and the next one is loaded every 10k steps



def load_data(device):
    """All training runs (float16) and the validation runs on the device."""
    return WindowData([HERE / "train_data" / f for f in TRAINING_FOLDERS], HERE / "train_data" / VALIDATION_FOLDER,
                      device=device, storage_dtype=STORAGE_DTYPE, window_seconds=WINDOW_SECONDS,
                      training_device=TRAINING_DEVICE, alternate_every=ALTERNATE_EVERY)


def run(log=print):
    """Train, store and evaluate the network with the settings above. Returns (model folder, evaluation dict)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.time()
    data = load_data(device)
    training = TRAINING
    name = model_name(BRANCH_LAYERS, TRUNK_LAYERS, BASIS_SIZE, data.nodes_per_stage, training, DATA_TAG,
                      WINDOW_SECONDS, ACTIVATION, BRANCH_POINTS_PER_STAGE)
    folder = MODELS / name
    folder.mkdir(parents=True, exist_ok=True)
    log(f"{name} on {device}")
    log(f"  data: {tuple(data.train_states.shape)} training, {tuple(data.validation_states.shape)} validation "
        f"({time.time() - start:.0f} s)")

    # network (initial weights drawn with the training seed) and training
    torch.manual_seed(training.seed)
    model = DeepONetWindow(BRANCH_LAYERS, TRUNK_LAYERS, BASIS_SIZE, data.nodes_per_stage, SIGNAL_RANGES,
                           WINDOW_SECONDS, ACTIVATION, BRANCH_POINTS_PER_STAGE).to(device)
    log(f"  {model.n_parameters():,} parameters")
    history = train_window_deeponet(model, data, training, folder / "network.pt", log)

    save_model(folder, model, {"training": asdict(training), "storage_dtype": str(STORAGE_DTYPE),
                               "training_folders": TRAINING_FOLDERS, "validation_folder": VALIDATION_FOLDER})
    (folder / "history.json").write_text(json.dumps(history))

    # all validation runs, every 30 s window predicted from the true profile at its start (open loop)
    rmse_per_field, temperature_rmse_over_time = restarted_errors(model, data.validation_states,
                                                                  data.validation_signals)
    best = int(np.argmin(history["validation_window"]))
    evaluation = {"restarted_rmse_per_field": dict(zip(FIELD_NAMES, rmse_per_field.tolist())),
                  "restarted_temperature_rmse_K_over_time": temperature_rmse_over_time.tolist(),
                  "units": "mol/m3, T in K; restarted: RMSE over the 30 validation runs, whole 15 min, every "
                           "second, 202 points, every 30 s window predicted from the true profile at its start",
                  "best_validation_window": history["validation_window"][best],
                  "best_validation_end_of_window": history["validation_end_of_window"][best],
                  "best_validation_step": history["step"][best],
                  "n_parameters": model.n_parameters(),
                  "training_time_s": history["time_s"][-1]}
    (folder / "evaluation.json").write_text(json.dumps(evaluation, indent=1))
    log(f"  restarted (30 s windows) T RMSE {rmse_per_field[7]:.3f} K, H2 RMSE {rmse_per_field[3]:.3f} mol/m3")
    return folder, evaluation


if __name__ == "__main__":
    run()
