"""Train the one-second NARX (_narx_window_lib.NarxStep) on the training runs, evaluate it chained over 30 s.

A simple feed-forward network; inputs: the start profile on the downsampled grid of the window
DeepONet (25 points per stage) and the 5 signals of one second; output: the whole stored profile
(202 points per field) one second later. Two hidden layers of 247 neurons give about the parameters
of the window DeepONet (562,306 against 562,138). Training as the window DeepONet: 300k steps on the
60,000 runs of deepO_window_training.TRAINING_FOLDERS, alternating between the folders every 10k steps.

Coarse-grid NARX (--node-stride 2): the same data downsampled to every second node (the stage inlet
and nodes 2, 4, ..., 100 of each stage, 51 points per stage), so the NARX predicts the profile on 50
nodes per stage (816 values instead of 1,616). Everything else as the fine NARX.

Evaluation: the NARX chained 30 times from the true profile (ChainedWindow, the MPC horizon) with the
evaluation of the window DeepONet, so it compares directly with it. Stored in models/<descriptive name>/:
network.pt, network.json, history.json and evaluation.json (deepO_window_training.py).

    uv run python narx_window_training.py                     the fine NARX (100 nodes per stage)
    uv run python narx_window_training.py --node-stride 2     the coarse-grid NARX (50 nodes per stage)
"""

import argparse
import json
import time
from dataclasses import asdict, replace

import numpy as np
import torch

import deepO_window_training as window_training
from _deepO_window_lib import ChainedWindow, WindowData, restarted_errors, train_window_deeponet
from _narx_window_lib import NarxStep, narx_model_name, save_model
from _physical_model import FIELD_NAMES

# =========================================================================== settings

HIDDEN_LAYERS = [247, 247]                # 562,306 parameters, about the window DeepONet's 562,138
ACTIVATION = "silu"                       # as the window DeepONets
BRANCH_POINTS_PER_STAGE = window_training.BRANCH_POINTS_PER_STAGE   # the DeepONet's input grid (25 per stage)
CHAINED_SECONDS = 30                      # evaluated chained over the 30 s MPC horizon
TRAINING = replace(window_training.TRAINING, steps=300_000)          # batch 512, lr 2e-3, ... as the DeepONet
NODE_STRIDE = 1                           # every NODE_STRIDE-th node of the data (2: the coarse-grid NARX,
                                          # set with --node-stride 2)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.time()
    data = WindowData([window_training.HERE / "train_data" / f for f in window_training.TRAINING_FOLDERS],
                      window_training.HERE / "train_data" / window_training.VALIDATION_FOLDER, device=device,
                      storage_dtype=window_training.STORAGE_DTYPE, window_seconds=1,
                      training_device=window_training.TRAINING_DEVICE, alternate_every=window_training.ALTERNATE_EVERY,
                      node_stride=NODE_STRIDE)
    name = narx_model_name(HIDDEN_LAYERS, data.nodes_per_stage, TRAINING, window_training.DATA_TAG,
                           BRANCH_POINTS_PER_STAGE, ACTIVATION)
    folder = window_training.MODELS / name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{name} on {device}, data loaded ({time.time() - start:.0f} s)", flush=True)

    torch.manual_seed(TRAINING.seed)
    model = NarxStep(HIDDEN_LAYERS, data.nodes_per_stage, window_training.SIGNAL_RANGES, BRANCH_POINTS_PER_STAGE,
                     ACTIVATION).to(device)
    print(f"  {model.n_parameters():,} parameters", flush=True)
    history = train_window_deeponet(model, data, TRAINING, folder / "network.pt")
    save_model(folder, model, {"training": asdict(TRAINING), "storage_dtype": str(window_training.STORAGE_DTYPE),
                               "training_folders": window_training.TRAINING_FOLDERS,
                               "validation_folder": window_training.VALIDATION_FOLDER,
                               "node_stride": NODE_STRIDE})
    (folder / "history.json").write_text(json.dumps(history))

    # the NARX chained over the 30 s windows of the validation runs, every window from the true profile (open loop)
    chained = ChainedWindow(model, CHAINED_SECONDS)
    rmse_per_field, temperature_rmse_over_time = restarted_errors(chained, data.validation_states,
                                                                  data.validation_signals)
    best = int(np.argmin(history["validation_window"]))
    evaluation = {"restarted_rmse_per_field": dict(zip(FIELD_NAMES, rmse_per_field.tolist())),
                  "restarted_temperature_rmse_K_over_time": temperature_rmse_over_time.tolist(),
                  "units": "mol/m3, T in K; restarted: the NARX chained 30 times from the true profile, as the 30 s "
                           "window DeepONet (deepO_window_training.py)",
                  "best_validation_one_second": history["validation_window"][best],
                  "best_validation_step": history["step"][best],
                  "n_parameters": model.n_parameters(),
                  "training_time_s": history["time_s"][-1]}
    (folder / "evaluation.json").write_text(json.dumps(evaluation, indent=1))
    print(f"  chained 30 s: restarted T RMSE {rmse_per_field[7]:.3f} K, H2 {rmse_per_field[3]:.3f} mol/m3", flush=True)
    print(f"done ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--node-stride", type=int, default=NODE_STRIDE,
                        help="keep every s-th node of the data (2: the coarse-grid NARX)")
    NODE_STRIDE = parser.parse_args().node_stride
    main()
