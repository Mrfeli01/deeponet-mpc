"""Generate the 200-point training data with all CPU cores, written to disk run by run.

Data: the physical model on 100 nodes per stage (200 grid points, plus the inlet of each stage: 1,616
stored values), long runs of 15 min, the full profile stored every 1 s. The inputs F_EtOH, F_H2O,
T_in, P_in may change only every 6 s (the MPC's sampling time), each with probability 0.5 at every
such instant (the same for all four); a move is a normal step with standard deviation 10 % of the
range (a reasonable MPC move), clipped to +-30 % of the range (3x that) and then to the range. No
slow runs, no large moves, no jumps to the range limits. In addition 20 % of the runs (4,000 of
the 20,000 training runs) hold the four inputs at one uniform random level for the whole run.
Pe: a new level on average every 6 min, at any second; k = 1. The signals of a run
come from _physical_model.TrainingDataGenerator (seed + index); start: the steam-filled reactor
settled for 10 min with the first signals.

Integration: the DAE form of the model, IDAS with the qr linear solver, one call per run.
Every worker builds the CasADi SX model once in its DAE form (PhysicalModel.dae(): the total molar
flow of every node is an algebraic variable, so the Jacobian is banded, 13k instead of 570k
nonzeros at 100 nodes per stage; the equations are those of the ODE form). IDAS integrates the
whole 15 min run in one call: output every second, the signals piecewise constant over the output
intervals (CasADi's grid integrator with controls u); the algebraic variables start consistent
(PhysicalModel.total_flows). The 10 min settling from the steam-filled reactor also gets
consistent initial derivatives (calc_ic off, init_xdot = ode(x0, z0)): IDAS's own consistent
initialisation (IDACalcIC) fails there for about a third of the runs. At 100 nodes per stage, a 15 min
run takes about 12 s, about 8x faster than the ODE form with CVODES and csparse. If IDAS fails (stiff corner of the input space), the run gets new random signals of the
same type (seed + index + attempt * SEED_OFFSET_PER_ATTEMPT) and is simulated again, up to
MAX_ATTEMPTS times; the attempt used is stored, so every run stays reproducible. A run that fails
every attempt is skipped (logged, stays "not done", a restart tries it again).

Tolerances rtol = RTOL, atol = ATOL (1e-6 / 1e-8).

Parallel and on disk. A pool of N_WORKERS processes (each builds the model and its integrators)
simulates the runs; the main process writes every finished run straight into a memory-mapped file, so a set never has to fit into memory at once, and records it as done.
After an interruption, a restart simulates only the runs not done yet.

Storage: one folder per set, train_data/<descriptive name>/:

    states.npy             (runs, 901, 1616) float32   the profiles at t = 0, 1 s, ..., 15 min

The profiles contain the first point of each stage (z = 0), which is no node of the model
(upwind nodes at z = dz .. L): per stage and field 101 values, point 0 the stage inlet, points
1 .. 100 the nodes. Stage-1 inlet: the feed (Eq. 4; C_EtOH, C_H2O from the flows, P_in and T_in,
T = T_in), from the signals of the second that ends at that instant (t = 0: the first signals);
at an input change the feed jumps, the record holds the value just before. Stage-2 inlet: the
stage-1 outlet (a copy of the last stage-1 node).
    signals.npy            (runs, 900, 6)    float64   [F_EtOH, F_H2O, T_in, P_in, k_scale, Pe_scale] per second
    time_min.npy           (901,)
    is_slow.npy, is_constant_input.npy, done.npy   (runs,) bool
    attempt.npy            (runs,) int8      0, or the attempt with new signals that succeeded
    description.json       generator settings, reactor parameters, integration, state layout

Load with load_run_folder (memory-mapped: only the parts used are read from disk).

    uv run python data_generation_parallel.py train            # one set (train2, train3: the further 20,000 runs)
    uv run python data_generation_parallel.py all              # validation, train, train2, train3 (the paper's data)
"""

import json
import os
import sys
import time
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import casadi as ca
import numpy as np

from _physical_model import (SIGNAL_NAMES, SIGNAL_UNITS, GeneratorSettings, PhysicalModel, ReactorParameters,
                             TrainingDataGenerator)

HERE = Path(__file__).resolve().parent


# =========================================================================== settings

N_WORKERS = max(1, (os.cpu_count() or 2) - 1)   # all logical cores but one (the writer process)

COMMON = GeneratorSettings(
    n_nodes_per_stage=100,                      # 200 axial points (1,600 states)
    sampling_time_min=1 / 60,                   # simulation and storage step 1 s (full profile every second)
    n_substeps=1,                               # one stored state per second
    trajectory_length_min=15.0,
    slow_fraction=0.0,                          # no slow runs
    input_ranges=((0.0018, 0.0024), (0.0085, 0.0112), (760.0, 910.0), (3.5, 8.5)),
    move_interval_min=0.1,                      # inputs may change only every 6 s (the MPC's sampling time)
    mean_hold_min=(0.2, 0.2, 0.2, 0.2),         # change probability per 6 s instant = 0.1 / 0.2 = 0.5, all inputs
    large_move_probability=0.0,                 # no moves to a new uniform level
    small_move_std=0.10,                        # a move: normal, std 10 % of the range (a reasonable MPC move)
    max_move_fraction=0.30,                     # clipped to +-30 % of the range (3x a reasonable move)
    slow_bound_probability=0.0,                 # no jumps to the range limits
    k_scale_range=(1.0, 1.0),
    Pe_scale_range=(0.5, 1.0),                  # Pe: a new level on average every 6 min, at any second
    degradation_mean_hold_min=6.0,
    nominal_probability=0.2,
    n_workers=N_WORKERS,
)

# changing-input runs + constant-input runs (20 % in every set); seeds: train uses 900000 .. 919999,
# train2 (the second 20,000 runs, same rules) 920000 .. 939999, train3 (the third 20,000 runs, same rules)
# 960000 .. 979999
SETS = {
    "validation": (replace(COMMON, n_trajectories=24, n_constant_input_trajectories=6, seed=940_000),
                   HERE / "train_data"),
    "train": (replace(COMMON, n_trajectories=16_000, n_constant_input_trajectories=4_000, seed=900_000),
              HERE / "train_data"),
    "train2": (replace(COMMON, n_trajectories=16_000, n_constant_input_trajectories=4_000, seed=920_000),
               HERE / "train_data"),
    "train3": (replace(COMMON, n_trajectories=16_000, n_constant_input_trajectories=4_000, seed=960_000),
               HERE / "train_data"),
}
PARAMETERS = ReactorParameters()

RTOL, ATOL = 1e-6, 1e-8                         # IDAS tolerances
LINEAR_SOLVER = "qr"                            # of IDAS (csparse: about 20x slower here)
MAX_ATTEMPTS = 5                                # a failing run is tried with new signals up to this often
SEED_OFFSET_PER_ATTEMPT = 1_000_000             # new signals: seed + index + attempt * offset (no overlap with other sets)


# =========================================================================== storage

def _open(folder, name, shape, dtype):
    """A .npy file in `folder`, memory-mapped for writing; created if missing, reopened otherwise."""
    path = folder / f"{name}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r+")
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def load_run_folder(folder, mmap=True):
    """A set written by this script: dict of arrays (states memory-mapped unless mmap=False) and its description."""
    folder = Path(folder)
    arrays = {name: np.load(folder / f"{name}.npy", mmap_mode="r" if mmap and name == "states" else None)
              for name in ("states", "signals", "time_min", "is_slow", "is_constant_input", "done", "attempt")}
    return arrays, json.loads((folder / "description.json").read_text())


# =========================================================================== simulation (worker processes)

_WORKER = {}


def _integrator_options():
    return {"reltol": RTOL, "abstol": ATOL, "max_num_steps": 100000, "linear_solver": LINEAR_SOLVER}


def _initialise_worker(generator):
    """Every worker builds the SX model once (DAE form) and the run and settling integrators."""
    s = generator.settings
    model = PhysicalModel(s.n_nodes_per_stage, generator.parameters)
    form = model.dae()
    dae = {"x": form["x"], "z": form["z"], "u": form["p"], "ode": form["ode"], "alg": form["alg"]}  # u: the 6 signals
    run_times = list(np.arange(1, s.n_intervals * s.n_substeps + 1) * s.sampling_time_min / s.n_substeps)
    _WORKER.update(generator=generator, dae=dae, total_flows=model.total_flows,
                   derivatives=ca.Function("derivatives", [form["x"], form["z"], form["p"]], [form["ode"]]),
                   run=ca.integrator("run", "idas", dae, 0.0, run_times, _integrator_options()))


def _consistent_flows(state, signals):
    """The algebraic variables (total molar flows at the nodes) for a state and the 6 signals."""
    return np.array(_WORKER["total_flows"](state, signals[:2], signals[2:])).ravel()


def _settle(start, signals):
    """The state after settling `start` for initial_settling_min with constant signals (6,).

    IDAS starts with consistent algebraic variables and derivatives (no IDACalcIC, which fails
    from the steam-filled reactor); init_xdot is an option, so the integrator is built per call (~0.1 s)."""
    flows = _consistent_flows(start, signals)
    derivatives = np.array(_WORKER["derivatives"](start, flows, signals)).ravel()
    options = {**_integrator_options(), "calc_ic": False, "init_xdot": list(derivatives)}
    settle = ca.integrator("settle", "idas", _WORKER["dae"], 0.0, [_WORKER["generator"].settings.initial_settling_min],
                           options)
    return np.array(settle(x0=start, z0=flows, u=signals)["xf"]).ravel()


def steam_filled_state(n_nodes_per_stage, T_in, P_in, parameters=PARAMETERS):
    """Initial condition scenario 1 of the paper: the reactor filled with steam at T_in and P_in
    (as PhysicalModel.steam_filled_state, without building the CasADi model in the worker)."""
    state = np.zeros((2, 8, n_nodes_per_stage))
    state[:, 1] = P_in * 1e5 / (parameters.gas_constant * T_in)                        # H2O
    state[:, 7] = T_in
    return state.ravel()


def with_stage_inlets(states, signals, n_nodes_per_stage, parameters=PARAMETERS):
    """The profiles (n_records, 16 n) with the first point of each stage added: (n_records, 16 (n + 1)).

    signals (n_records, 6): the signals that determine the feed at each record."""
    n, R = n_nodes_per_stage, parameters.gas_constant
    nodes = np.asarray(states).reshape(len(states), 2, 8, n)
    F_EtOH, F_H2O, T_in, P_in = (signals[:, i] for i in range(4))
    total_concentration = P_in * 1e5 / (R * T_in)
    feed = np.zeros((len(states), 8))
    feed[:, 0] = F_EtOH / (F_EtOH + F_H2O) * total_concentration
    feed[:, 1] = F_H2O / (F_EtOH + F_H2O) * total_concentration
    feed[:, 7] = T_in
    inlets = np.stack([feed, nodes[:, 0, :, -1]], axis=1)                       # (n_records, 2 stages, 8)
    return np.concatenate([inlets[..., None], nodes], axis=-1).reshape(len(states), 16 * (n + 1))


def simulate_run(index):
    """Run `index`: (index, states (n_records, n_states) float32, signals, is_slow, is_constant_input, attempt, note).

    attempt: 0, or the attempt with new signals that succeeded; note: None, or why attempts failed
    (states None if all MAX_ATTEMPTS failed)."""
    generator = _WORKER["generator"]
    s = generator.settings
    failures = []
    for attempt in range(MAX_ATTEMPTS):
        signals, slow, constant = generator.trajectory_signals(index, attempt * SEED_OFFSET_PER_ATTEMPT)
        try:
            # start: the steam-filled reactor, settled with the first signals (as TrainingDataGenerator)
            start = steam_filled_state(s.n_nodes_per_stage, signals[0, 2], signals[0, 3], generator.parameters)
            state = _settle(start, signals[0])
            # the whole run in one call: the signals piecewise constant over the output intervals
            controls = np.repeat(signals, s.n_substeps, axis=0).T                      # (6, n_outputs)
            run = np.array(_WORKER["run"](x0=state, z0=_consistent_flows(state, signals[0]), u=controls)["xf"]).T
        except RuntimeError as error:
            failures.append(f"attempt {attempt}: {str(error).splitlines()[-1][:150]}")
            continue
        note = "; ".join(failures) + f"; attempt {attempt} succeeded" if failures else None
        profiles = np.vstack([state[None], run])
        feed_signals = np.repeat(signals, s.n_substeps, axis=0)                       # in effect up to each record
        profiles = with_stage_inlets(profiles, np.vstack([signals[:1], feed_signals]), s.n_nodes_per_stage,
                                     generator.parameters)
        return index, profiles.astype(np.float32), signals, slow, constant, attempt, note
    return index, None, signals, slow, constant, None, "failed: " + "; ".join(failures)


# =========================================================================== generation

def generate(set_name, settings, directory, parameters=PARAMETERS, log=print):
    """Simulate the runs of one set that are not done yet; returns the folder of the set."""
    generator = TrainingDataGenerator(settings, parameters)
    folder = Path(directory) / generator.dataset_name(set_name)
    folder.mkdir(parents=True, exist_ok=True)
    n_runs = settings.n_trajectories + settings.n_constant_input_trajectories
    n_records = settings.n_intervals * settings.n_substeps + 1
    n_states = 2 * 8 * (settings.n_nodes_per_stage + 1)            # with the inlet of each stage

    states = _open(folder, "states", (n_runs, n_records, n_states), np.float32)
    signals = _open(folder, "signals", (n_runs, settings.n_intervals, 6), np.float64)
    is_slow = _open(folder, "is_slow", (n_runs,), bool)
    is_constant = _open(folder, "is_constant_input", (n_runs,), bool)
    done = _open(folder, "done", (n_runs,), bool)
    attempts = _open(folder, "attempt", (n_runs,), np.int8)
    np.save(folder / "time_min.npy", np.arange(n_records) * settings.sampling_time_min / settings.n_substeps)
    (folder / "description.json").write_text(json.dumps({
        "set": set_name, "generator_settings": asdict(settings), "reactor_parameters": asdict(parameters),
        "signal_names": list(SIGNAL_NAMES), "signal_units": list(SIGNAL_UNITS),
        "state_layout": "[C_1..C_7, T] of stage 1, then of stage 2; n + 1 values each: point 0 the stage inlet "
                        "(z = 0; stage 1: feed of the signals of the second just ended, stage 2: stage-1 outlet), "
                        "point k the node at z = k dz",
        "states_shape": [n_runs, n_records, n_states], "origin": "data_generation_parallel.py",
        "integration": {"rtol": RTOL, "atol": ATOL, "integrator": f"idas ({LINEAR_SOLVER}), DAE form of the SX model",
                        "one_call_per_run": True, "max_attempts": MAX_ATTEMPTS,
                        "seed_offset_per_attempt": SEED_OFFSET_PER_ATTEMPT}}, indent=1))

    todo = [i for i in range(n_runs) if not done[i]]
    log(f"{folder.name}: {n_runs - len(todo)} of {n_runs} runs done, {len(todo)} to simulate with "
        f"{settings.n_workers} workers")
    start = time.time()
    with Pool(settings.n_workers, initializer=_initialise_worker, initargs=(generator,)) as pool:
        for count, (i, run_states, run_signals, slow, constant, attempt, note) in enumerate(
                pool.imap_unordered(simulate_run, todo), 1):
            if note:
                log(f"  run {i}: {note}")
            if run_states is None:                            # failed: logged, stays "not done"
                continue
            states[i], signals[i], is_slow[i], is_constant[i], attempts[i] = run_states, run_signals, slow, constant, attempt
            done[i] = True
            if count % 20 == 0 or count == len(todo):
                for array in (states, signals, is_slow, is_constant, attempts, done):
                    array.flush()                             # on disk: a restart continues from here
                elapsed = time.time() - start
                log(f"  {count}/{len(todo)} runs, {elapsed / 60:.1f} min, "
                    f"about {elapsed / count * (len(todo) - count) / 60:.0f} min left")
    for array in (states, signals, is_slow, is_constant, attempts, done):
        array.flush()
    if not np.all(done):
        log(f"  {int(np.sum(~np.asarray(done)))} runs not done (failed); a restart tries them again")
    return folder


if __name__ == "__main__":
    names = list(SETS) if sys.argv[1:] == ["all"] else sys.argv[1:]
    if not names or any(name not in SETS for name in names):
        raise SystemExit(f"usage: uv run python data_generation_parallel.py {{{'|'.join(SETS)}|all}} ...")
    for name in names:
        settings, directory = SETS[name]
        folder = generate(name, settings, directory)
        print(f"{name}: written to {folder}", flush=True)
