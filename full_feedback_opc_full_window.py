"""Closed-loop study with full state feedback: the full-window DeepONet MPC and the NARX MPC benchmark.

The DeepONet MPC (_deepOPC_full_window.FullWindowExactPathConOPC) predicts ONE window of 30 s with the
window DeepONet (_deepO_window_lib.DeepONetWindow), with 5 input moves of 6 s, the objective and the
cold-spot constraint at the evaluation instants (every second 1 .. 30 s). The benchmark is the do-mpc
MPC with the one-second NARX.

Plant. The physical model (_physical_model) with 100 nodes per stage (the discretisation of the
window DeepONet's training data), CVODES. Every sampling interval (Ts = 6 s) the controller
receives the true plant state as the stored profile (the 100 nodes per stage plus the stage
inlets: the feed of the inputs applied so far, and the stage-1 outlet) and the true fouling
factor Pe; its first input is applied for one interval.

Controllers (CONTROLLERS)
    DeepOPC-window   FullWindowExactPathConOPC with the window DeepONet: the cold spot (xi*, T*)
                     is a decision variable at every evaluation instant, T* >= T_MIN exactly there
    DeepOPC-masked   MaskedFullWindowExactPathConOPC: the same with the causal (masked) prediction, an
                     instant in move interval m sees only moves 0 .. m
    NARX             _narx_mpc_full_window.NarxWindowMPC (do-mpc) with the one-second NARX
                     (_narx_window_lib.NarxStep, chained 6 x per move): T >= T_MIN at all 100 stage-1
                     nodes at the move instants 6, 12, ..., 30 s; horizon 5 moves (only once its
                     model exists)
    NARX-coarse      the same with the coarse-grid NARX: trained on every second
                     node of the same data (50 nodes per stage), T >= T_MIN at its 50 stage-1 nodes; it
                     receives the plant profile on its grid (coarse_point_index), and its objective uses
                     the permeate flow summed over its 50 stage-2 cells (only once its model exists)
The input bounds, the input-change penalty (on the 5 moves), the scaling and the IPOPT settings
are the same for all controllers (settings below).

Fouling scenarios (SCENARIOS, Pe of the plant over time t in min, known to the controllers)
    nominal   Pe = 1
    fault     Pe = 1 for t < 1.5, then 0.6  (inside the first maximisation phase)

Demand schedule (DEMAND_SCHEDULE). A downstream process determines how much H2 it can take:
    0 - 3 min   maximise the H2 production
    3 - 5 min   track F_ref = 0.55 mmol/min
    5 - 7 min   track F_ref = 0.45 mmol/min
    7 - 9 min   maximise again

Objective of every controller (the schedule is known in advance: time-varying parameters at the
predicted instants):

    min  (1/J) sum_{j=1}^{J} l_e(x(t_j), d(t_j))  +  sum_{m=0}^{4} sum_i R_i (u_i,m - u_i,m-1)^2
    l_e(x, d) = w_max(t) * ( - F_perm(x) / F_nom )  +  w_track(t) * ( (F_perm(x) - F_ref(t)) / F_nom )^2
    d(t) = [w_max, w_track, F_ref]: [1, 0, -] when maximising, [0, TRACKING_WEIGHT, F_ref] when tracking

    F_perm   permeate H2 flow through the membrane (Sieverts' law summed over the stage-2 cells,
             the physical model's sensor), the H2 production
    F_nom    the permeate flow of the plant at the start (normalisation, cost ~ -1 per step)
    R_i      input-change penalty of input i, R_TERM (physical units, the weight taken as it is)
    t_j      the evaluation instants of the window (J of them), u_m the 5 moves of 6 s

Start (identical for all runs): steam-filled reactor settled for 10 min at the middle of the
input ranges, but with T_in chosen by bisection so that the settled plant cold spot is
T_MIN + START_COLD_SPOT_MARGIN_K (790 K), i.e. the constraint holds at t_0 for every controller.

Evaluation, with the plant, from t_1 on (per run)
    closed-loop cost   l_k = l_e(x_plant(t_{k+1}), d(t_{k+1})) + sum_i R_i (u_i,k - u_i,k-1)^2
    H2 produced        sum_k F_perm(t_k) Ts, mol; per demand phase: mean flow, RMS tracking error
    violation          v_k = max(0, T_MIN - T_cold,plant(t_k)): maximum (K), share of the instants
                       with v_k > 0, integral sum_k v_k Ts (K min)
    computation        solve time (mean, max), iterations, failed solves
    prediction         the controller's cold spot T* at t = 6 s (the next sampling instant) against
                       the plant's cold spot there: mean and maximum absolute mismatch
    T_cold,plant       the minimum of the cubic spline through the stage-1 inlet (feed T_in) and the
                       stage-1 nodes (100 per stage, 0.154 cm apart) (plant_cold_spot)
    full grid          DeepOPC: after each solve, the cold spot of its own prediction at every second
                       1 .. 30 s (FULL_GRID_S) on COLD_SPOT_SEARCH_POINTS positions of stage 1, endpoints
                       included (the check that the selected cold spot is the global minimum)

Study folder results/<STUDY_NAME>/ (descriptive name from the settings):
    start.npz, start.json            the common start (inputs, state, cold spot, F_nom)
    runs/<controller>_<scenario>.npz/.json   each run, saved as soon as it ends
    study.json, log.txt              settings and the console log
A restart skips the runs that are already in runs/ (resume after a crash or an interruption). The paper's
figures and tables are made from these runs by plot_paper_results.py and plot_r_scaling.py.

    uv run python full_feedback_opc_full_window.py              # all runs (the missing ones)
    uv run python full_feedback_opc_full_window.py --controllers DeepOPC-window --scenarios fault \
        --r-term F_EtOH=1666666.66 F_H2O=82304.526 T_in=0.00026666666 P_in=0.24     # an R-scaling run (own folder)
"""

import argparse
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

import casadi as ca
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from _deepO_window_lib import coarse_point_index
from _deepO_window_lib import load_model as load_deeponet
from _deepOPC_full_window import (COLD_SPOT, INPUT_NAMES, FullWindowExactPathConOPC, FullWindowOPCSettings,
                                  MaskedFullWindowExactPathConOPC,
                                  plant_profile_index)
from _narx_mpc_full_window import NarxWindowMPC, NarxWindowMPCSettings
from _narx_window_lib import load_model as load_narx
from _physical_model import FIELD_NAMES, PhysicalModel, PlantIntegrator, ReactorParameters
from _torch2do_mpc import WindowDeepONetToCasadi
from data_generation_parallel import with_stage_inlets

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


# =========================================================================== settings

DEEPONET_MODEL = ("deeponet_win30s_in50_out202_b2x400_t2x120_p50_silu_steps300k_bs512_lr0.002_seed0_"
                  "n100-moves6s-60000")      # the window DeepONet of both DeepOPC controllers (models/<name>/)
MODEL_TAG = "p50_60000runs"               # short name of the model in the study folder name

# fouling factor of the plant over time t (min), known to the controllers
SCENARIOS = {"nominal": lambda t: 1.0,
             "fault": lambda t: 1.0 if t < 1.5 else 0.6}

# demand of the downstream process: (start min, end min, mode, F_ref mol/min); mode "max" or "track"
DEMAND_SCHEDULE = [(0.0, 3.0, "max", None),
                   (3.0, 5.0, "track", 0.55e-3),
                   (5.0, 7.0, "track", 0.45e-3),
                   (7.0, 9.0, "max", None)]
DURATION_MIN = DEMAND_SCHEDULE[-1][1]     # closed-loop run, 9 min
TRACKING_WEIGHT = 100.0                   # w_track: a 10 % deviation costs like one step of the max objective

SAMPLING_TIME_MIN = 0.1                   # Ts = 6 s = one input move of the window MPC
PLANT_NODES_PER_STAGE = 100               # the discretisation of the window DeepONet's training data
EVALUATION_INSTANTS_S = tuple(range(1, 31))   # objective and constraints every second of the 30 s window
FULL_GRID_S = tuple(range(1, 31))         # after each solve: cold spot of the prediction at every second (the
COLD_SPOT_SEARCH_POINTS = 2001            # constraint checked on the full grid), on this many stage-1 positions
T_MIN = 780.0                             # K, cold-spot limit
# input-change penalty R_i (u_i,m - u_i,m-1)^2 per input, physical units ((mol/min)^-2, K^-2, bar^-2), passed
# to the controllers as it is (FullWindowOPCSettings.R_term, NarxWindowMPCSettings.R_term).
R_TERM = {"F_EtOH": 8.3333333e5, "F_H2O": 4.1152263e4, "T_in": 1.3333333e-4, "P_in": 0.12}

# input ranges = training ranges of both networks: the input bounds of the controllers
INPUT_RANGES = {"F_EtOH": (0.0018, 0.0024), "F_H2O": (0.0085, 0.0112), "T_in": (760.0, 910.0), "P_in": (3.5, 8.5)}

# solver scaling of the decision variables (orders of magnitude; no effect on the solution)
SCALING = {"T": 100.0, "F_EtOH": 1e-3, "F_H2O": 1e-2, "T_in": 100.0, "P_in": 1.0}

SETTLE_MIN = 10.0                         # settling of the steam-filled start
START_COLD_SPOT_MARGIN_K = 10.0           # start: settled plant cold spot = T_MIN + this margin

# the DeepOPC's 6 s prediction of the stage-1 temperature stored in every run (Fig. 4 of the paper)
SNAPSHOT_LENGTH_CM = 1.0                  # stored part of stage 1 behind the inlet
SNAPSHOT_POINTS = 200                     # points of the stored 6 s prediction on [0, SNAPSHOT_LENGTH_CM]

NARX_MODEL = "narx_1s_in50_out202_h2x247_silu_steps300k_bs512_lr0.002_seed0_n100-moves6s-60000"
# the NARX benchmarks (do-mpc, T >= T_MIN on all stage-1 nodes of their grid) run only if their model exists
NARX_COARSE_MODEL = "narx_1s_in50_out102_h2x247_silu_steps300k_bs512_lr0.002_seed0_n100-moves6s-60000"
# the NARX trained on every second node of the same data (50 nodes per stage), otherwise as NARX_MODEL
# (narx_window_training.py --node-stride 2)
NARX_MODELS = {"NARX": NARX_MODEL, "NARX-coarse": NARX_COARSE_MODEL}     # the do-mpc controllers and their models
CONTROLLERS = (["DeepOPC-window", "DeepOPC-masked"]
               + [name for name, model in NARX_MODELS.items() if (HERE / "models" / model / "network.pt").exists()])
DEEPOPC_CONTROLLERS = {"DeepOPC-window": FullWindowExactPathConOPC, "DeepOPC-masked": MaskedFullWindowExactPathConOPC}
ALL_CONTROLLERS = [*DEEPOPC_CONTROLLERS, *NARX_MODELS]     # the choices of --controllers


def study_name():
    """The descriptive name of the study folder from the current settings."""
    return (f"full_feedback_study_full_window_{MODEL_TAG}_Tmin{T_MIN:g}_win30s_eval{len(EVALUATION_INSTANTS_S)}"
            f"_{DURATION_MIN:g}min_demand_{_r_term_tag()}_w{TRACKING_WEIGHT:g}"
            f"_plant{2 * PLANT_NODES_PER_STAGE}_thread")      # _thread: the masked branches run in parallel threads


def _r_term_tag():
    """R and the four weights of R_TERM in input order, e.g. R8.33e+06_4.12e+05_0.000133_0.12."""
    return "R" + "_".join(f"{R_TERM.get(name, 0.0):.3g}" for name in INPUT_RANGES)


def r_term():
    """The input-change weights R_i of R_TERM as an array in input order (INPUT_RANGES), 0 for missing inputs."""
    return np.array([R_TERM.get(name, 0.0) for name in INPUT_RANGES])


STUDY_NAME = study_name()
STUDY = RESULTS / STUDY_NAME


def log(message):
    """Print and append to the study's log.txt."""
    print(message, flush=True)
    STUDY.mkdir(parents=True, exist_ok=True)
    with open(STUDY / "log.txt", "a", encoding="utf-8") as file:
        file.write(message + "\n")


# =========================================================================== plant, demand, objective

def permeate_flow_function(symbol_type="MX", nodes_per_stage=PLANT_NODES_PER_STAGE):
    """CasADi Function (plant profile (16 n, 1600 for the plant), Pe) -> permeate H2 flow, mol/min (the physical
    model's sensor, summed over the n stage-2 cells; n = 50 for the coarse-grid NARX)."""
    sensors = PhysicalModel(nodes_per_stage).outlet_sensors(symbol_type)
    symbol = getattr(ca, symbol_type)
    profile, Pe = symbol.sym("profile", 16 * nodes_per_stage), symbol.sym("Pe")
    return ca.Function("permeate_flow", [profile, Pe], [sensors(profile, Pe)[1]])


def settled_state(inputs, Pe=1.0):
    """Steam-filled reactor settled for SETTLE_MIN at the inputs (4,) and Pe: a state (1600,)."""
    model = PhysicalModel(PLANT_NODES_PER_STAGE)
    settle = PlantIntegrator(model, sampling_time=SETTLE_MIN, n_substeps=1)
    parameters = model.parameter_vector(inputs[2], inputs[3], 1.0, Pe)
    return np.asarray(settle.step(model.steam_filled_state(inputs[2], inputs[3]), inputs[:2], parameters)).ravel()


def plant_cold_spot(state, T_in):
    """Plant cold spot (z in cm, T in K): the minimum of the cubic spline through the stage-1 inlet (the feed
    temperature T_in at z = 0) and the stage-1 nodes (node k at k dz).
    """


    temperature = state[plant_profile_index("T", np.arange(PLANT_NODES_PER_STAGE), PLANT_NODES_PER_STAGE)]
    z = 100 * ReactorParameters().length_stage_1 / PLANT_NODES_PER_STAGE * np.arange(PLANT_NODES_PER_STAGE + 1)
    spline = CubicSpline(z, np.r_[T_in, temperature])
    candidates = np.r_[z[0], spline.derivative().roots(extrapolate=False), z[-1]]   # stationary points and the ends
    values = spline(candidates)
    i = int(np.argmin(values))
    return float(candidates[i]), float(values[i])


def find_start():
    """The common start: mid inputs, T_in by bisection so that the settled cold spot is T_MIN + margin.

    Returns (inputs (4,), state (1600,), cold-spot temperature). The cold spot rises with T_in."""
    target = T_MIN + START_COLD_SPOT_MARGIN_K
    inputs = np.array([np.mean(INPUT_RANGES[name]) for name in INPUT_NAMES])
    cold_spot = lambda T_in: plant_cold_spot(settled_state(np.r_[inputs[:2], T_in, inputs[3]]), T_in)[1]
    low, high = INPUT_RANGES["T_in"]
    if not cold_spot(low) < target < cold_spot(high):
        raise RuntimeError(f"no T_in in {INPUT_RANGES['T_in']} gives a settled cold spot of {target} K")
    for _ in range(20):                                                     # interval 150 K / 2^20
        middle = 0.5 * (low + high)
        low, high = (middle, high) if cold_spot(middle) < target else (low, middle)
    inputs[2] = 0.5 * (low + high)
    state = settled_state(inputs)
    return inputs, state, plant_cold_spot(state, inputs[2])[1]


def stored_profile(state, u_prev, Pe):
    """Plant state (1600) -> the stored profile (1616) the window DeepONet takes: with the stage inlets
    (the feed of the inputs u_prev applied so far, and the stage-1 outlet)."""
    return with_stage_inlets(np.asarray(state)[None], np.r_[u_prev, 1.0, Pe][None], PLANT_NODES_PER_STAGE)[0]


def controller_nodes(name, networks):
    """Nodes per stage of the grid the controller `name` works on: the plant's (100) for the DeepOPC (it
    receives the stored profile), the NARX's own grid for a do-mpc controller (50 for NARX-coarse)."""
    return PLANT_NODES_PER_STAGE if name in DEEPOPC_CONTROLLERS else networks[name].nodes_per_stage


def controller_profile(state, u_prev, Pe, nodes_per_stage):
    """The stored profile the controller receives: stored_profile on the plant grid, downsampled to every
    (100 / n)-th node (with the stage inlets and outlets, coarse_point_index) for a coarser controller grid."""
    profile = stored_profile(state, u_prev, Pe)
    if nodes_per_stage == PLANT_NODES_PER_STAGE:
        return profile
    return profile[coarse_point_index(PLANT_NODES_PER_STAGE, PLANT_NODES_PER_STAGE // nodes_per_stage)]


def demand(t_min):
    """d(t) = [w_max, w_track, F_ref] of the demand schedule at the time t_min (see the module docstring)."""
    for start, end, mode, reference in DEMAND_SCHEDULE:
        if start - 1e-9 <= t_min < end - 1e-9:
            break                                         # times at or after the end keep the last phase
    return np.array([1.0, 0.0, 0.0]) if mode == "max" else np.array([0.0, TRACKING_WEIGHT, reference])


def demand_objective_function(permeate, nominal_flow, symbol_type="MX", nodes_per_stage=PLANT_NODES_PER_STAGE):
    """CasADi Function (profile (16 n), Pe, d) -> l_e = w_max (-F_perm / F_nom) + w_track ((F_perm - F_ref) / F_nom)^2,
    with `permeate` a permeate_flow_function of the same n."""
    symbol = getattr(ca, symbol_type)
    profile, Pe, d = symbol.sym("profile", 16 * nodes_per_stage), symbol.sym("Pe"), symbol.sym("d", 3)
    flow = permeate(profile, Pe)
    cost = d[0] * (-flow / nominal_flow) + d[1] * ((flow - d[2]) / nominal_flow) ** 2
    return ca.Function("demand_objective", [profile, Pe, d], [cost])


# =========================================================================== controllers

def build_controller(name, networks, objective):
    """The controller `name` with the common objective (a demand_objective_function on the controller's grid,
    controller_nodes), input bounds, input-change penalty and scaling."""
    seconds_per_move = int(round(60 * SAMPLING_TIME_MIN))
    if name in DEEPOPC_CONTROLLERS:
        settings = FullWindowOPCSettings(seconds_per_move=seconds_per_move, evaluation_instants_s=EVALUATION_INSTANTS_S,
                                         R_term=R_TERM)
        mpc = DEEPOPC_CONTROLLERS[name](networks["deeponet"], settings)
        mpc.set_lb(COLD_SPOT, T_MIN)                                        # exact path constraint at the cold spot
    else:                                       # "NARX", "NARX-coarse": do-mpc, T >= T_MIN on all its stage-1 nodes
        mpc = NarxWindowMPC(networks[name], NarxWindowMPCSettings(n_horizon=30 // seconds_per_move,
                                                                  seconds_per_move=seconds_per_move, R_term=R_TERM))
        mpc.set_lb("T", T_MIN, nodes=np.arange(mpc.n))
    for input_name, (lower, upper) in INPUT_RANGES.items():
        mpc.set_input_bounds(input_name, lower, upper)
    mpc.set_tvp(3)                                                          # d = [w_max, w_track, F_ref]
    mpc.set_tvp_fun(demand)
    mpc.set_economic_objective(objective, 1.0)
    for variable, value in SCALING.items():
        mpc.add_scaling(variable, value)
    mpc.setup()
    return mpc


def next_instant_index(name):
    """Index of the prediction at Ts (6 s, the next sampling instant): in EVALUATION_INSTANTS_S for the
    DeepOPC; 0 for the NARX (its predictions are at the move instants 6, 12, ... s)."""
    if name not in DEEPOPC_CONTROLLERS:
        return 0
    return EVALUATION_INSTANTS_S.index(int(round(60 * SAMPLING_TIME_MIN)))


def predicted_cold_spot(name, mpc):
    """The controller's own cold spot at the next sampling instant (6 s) of every step: (z cm, T K), (K,) each.

    DeepOPC: xi*, T* at 6 s (decision variables). NARX: the coldest constrained stage-1 node of its
    predicted profile at 6 s (no continuous cold spot)."""
    d = mpc.data
    if name in DEEPOPC_CONTROLLERS:
        j = next_instant_index(name)
        return np.array([z[j] for z in d["cold_spot_z_cm"]]), np.array([T[j] for T in d["cold_spot_T"]])
    spacing = 100 * ReactorParameters().length_stage_1 / mpc.n                  # the NARX's own grid
    return spacing * np.array(d["predicted_grid_min_z_node"], float), np.array(d["predicted_grid_min_T"])


# =========================================================================== one closed-loop run

def run(name, scenario, start, networks, permeate, objective):
    """One closed loop: controller `name`, fouling `scenario`, common `start`. Returns a dict of arrays."""
    u_prev, x, nominal_flow = start["inputs"].copy(), start["state"].copy(), start["nominal_flow"]
    Pe_of = SCENARIOS[scenario]
    plant = PhysicalModel(PLANT_NODES_PER_STAGE)
    integrator = PlantIntegrator(plant, SAMPLING_TIME_MIN, n_substeps=1)

    # the controller's grid: its own permeate flow and objective there (the closed-loop cost below stays the plant's)
    nodes = controller_nodes(name, networks)
    controller_permeate, controller_objective = permeate, objective
    if nodes != PLANT_NODES_PER_STAGE:
        controller_permeate = permeate_flow_function(nodes_per_stage=nodes)
        controller_objective = demand_objective_function(controller_permeate, nominal_flow, nodes_per_stage=nodes)
    mpc = build_controller(name, networks, controller_objective)
    mpc.set_initial_state(controller_profile(x, u_prev, Pe_of(0.0), nodes), u_prev, Pe_of(0.0))
    n_steps = int(round(DURATION_MIN / SAMPLING_TIME_MIN))
    states, inputs, flows, stage_costs, Pe_values = [x], [], [nominal_flow], [], []
    cold_spots = [plant_cold_spot(x, u_prev[2])]

    for k in range(n_steps):
        # the controller with the true state and Pe, then one interval of the plant with its first input
        Pe = Pe_of(k * SAMPLING_TIME_MIN)
        u = mpc.make_step(controller_profile(x, u_prev, Pe, nodes), Pe)
        x = np.asarray(integrator.step(x, u[:2], plant.parameter_vector(u[2], u[3], 1.0, Pe))).ravel()

        # closed-loop cost with the plant (flow with the Pe of the interval, as the plant's sensor)
        flow = float(permeate(x, Pe))
        stage_costs.append(float(objective(x, Pe, demand((k + 1) * SAMPLING_TIME_MIN)))
                           + np.sum(r_term() * (u - u_prev) ** 2))
        states.append(x)
        inputs.append(u)
        flows.append(flow)
        cold_spots.append(plant_cold_spot(x, u[2]))
        Pe_values.append(Pe)
        u_prev = u
        if k % 10 == 0 or not mpc.data["success"][-1]:
            log(f"    {name} {scenario} t = {(k + 1) * SAMPLING_TIME_MIN:4.1f} min  Pe {Pe:.2f}  F_perm {flow:.3e}  "
                f"cold spot {cold_spots[-1][1]:.1f} K  {mpc.data['solve_time_s'][-1]:.1f} s, "
                f"{mpc.data['iterations'][-1]} it, {mpc.data['status'][-1]}")

    d = mpc.data
    profile_6s = {}
    if name in DEEPOPC_CONTROLLERS:
        # the controller's continuous stage-1 profile at 6 s (snapshots), and its cold spot at every second of
        # the window after the solve (the check that the selected cold spot is the global minimum)
        network, masked = networks["deeponet"].model, name == "DeepOPC-masked"
        z_grid = np.linspace(0.0, SNAPSHOT_LENGTH_CM, SNAPSHOT_POINTS)
        profile_6s = {"predicted_stage1_z_cm": z_grid,
                      "predicted_stage1_T_6s": np.array([
                          predicted_stage1_temperature(network, x0, moves, Pe, z_grid, masked=masked)
                          for x0, moves, Pe in zip(d["x0"], d["predicted_inputs"], Pe_values)])}
        full_grid = np.array([predicted_full_grid_cold_spots(network, x0, moves, Pe, masked)
                              for x0, moves, Pe in zip(d["x0"], d["predicted_inputs"], Pe_values)])
        profile_6s.update({"full_grid_cold_spot_z_cm": full_grid[..., 0], "full_grid_cold_spot_T": full_grid[..., 1],
                           # the planned moves of every step (K, 5, 4): with the stored states they reproduce
                           # every prediction of the controller
                           "predicted_inputs": np.array(d["predicted_inputs"])})
    controller_z, controller_T = predicted_cold_spot(name, mpc)
    j = next_instant_index(name)
    t = SAMPLING_TIME_MIN * np.arange(n_steps + 1)
    return {"time_min": t, "states": np.array(states), "inputs": np.array(inputs), "Pe": np.array(Pe_values),
            "permeate_flow": np.array(flows),
            "predicted_permeate_flow": np.array([float(controller_permeate(p[j], Pe))
                                                 for p, Pe in zip(d["predicted_profiles"], Pe_values)]),
            "stage_cost": np.array(stage_costs), "nominal_flow": nominal_flow,
            "demand": np.array([demand(time_min) for time_min in t]),
            "plant_cold_spot_z_cm": np.array([c[0] for c in cold_spots]),
            "plant_cold_spot_T": np.array([c[1] for c in cold_spots]),
            "controller_cold_spot_z_cm": controller_z, "controller_cold_spot_T": controller_T,
            "controller_min_cold_spot_T": (np.array([T.min() for T in d["cold_spot_T"]]) if name in DEEPOPC_CONTROLLERS
                                           else controller_T),
            "solve_time_s": np.array(d["solve_time_s"]), "iterations": np.array(d["iterations"]),
            "success": np.array(d["success"]), **profile_6s}


# =========================================================================== metrics

def metrics(result):
    """The evaluation of one run (see the module docstring), as a flat dict of numbers."""
    t, flow, Ts = result["time_min"], result["permeate_flow"], SAMPLING_TIME_MIN
    violation = np.maximum(0.0, T_MIN - result["plant_cold_spot_T"][1:])                 # t_1 .. t_K
    m = {"H2_produced_mmol": 1e3 * float(np.sum(flow[1:]) * Ts),
         "accumulated_cost": float(np.sum(result["stage_cost"])),
         "max_violation_K": float(violation.max()),
         "violated_fraction_percent": 100.0 * float(np.mean(violation > 0)),
         "violation_integral_K_min": float(np.sum(violation) * Ts),
         "min_plant_cold_spot_K": float(result["plant_cold_spot_T"][1:].min()),
         "solve_time_mean_s": float(np.mean(result["solve_time_s"])),
         "solve_time_max_s": float(np.max(result["solve_time_s"])),
         "iterations_mean": float(np.mean(result["iterations"])),
         "failed_solves": int(np.sum(~result["success"])),
         "cold_spot_mismatch_6s_mean_K": float(np.mean(np.abs(result["controller_cold_spot_T"]
                                                              - result["plant_cold_spot_T"][1:]))),
         "cold_spot_mismatch_6s_max_K": float(np.max(np.abs(result["controller_cold_spot_T"]
                                                            - result["plant_cold_spot_T"][1:])))}
    if "full_grid_cold_spot_T" in result:            # DeepOPC: its prediction checked at every second after the solve
        full_grid_min = float(result["full_grid_cold_spot_T"].min())
        m.update({"full_grid_min_predicted_cold_spot_K": full_grid_min,
                  "full_grid_max_violation_K": max(0.0, T_MIN - full_grid_min)})
    for number, (start, end, mode, reference) in enumerate(DEMAND_SCHEDULE, start=1):
        inside = (t > start + 1e-9) & (t <= end + 1e-9)
        m[f"phase{number}_{mode}_mean_flow_mmol_min"] = 1e3 * float(flow[inside].mean())
        if mode == "track":
            m[f"phase{number}_rms_tracking_error_mmol_min"] = 1e3 * float(np.sqrt(np.mean((flow[inside] - reference) ** 2)))
    return m






# =========================================================================== predictions after the solve





def predicted_stage1_temperature(network, x0, moves, Pe, z_cm, masked, second=None):
    """The DeepOPC's prediction of the stage-1 temperature at t_k + `second` (default Ts) at the positions z_cm
    (cm behind the inlet): the window DeepONet (torch, float64) from the stored start profile x0 with the planned
    moves (M, 4) (each held Ts), Pe held; masked: an instant in (m Ts, (m+1) Ts] sees the moves after m replaced
    by move m (the DeepOPC-masked prediction)."""
    W, Ts = network.window_seconds, int(round(60 * SAMPLING_TIME_MIN))
    second = Ts if second is None else second
    last = max(int(np.ceil(round(second, 9) / Ts)) - 1, 0) if masked else W   # last move this instant sees
    moves = np.asarray(moves, float)
    signals = np.array([np.r_[moves[min(s // Ts, last)], Pe] for s in range(W)])
    xi = np.asarray(z_cm, float) / (2 * 100 * ReactorParameters().length_stage_1)
    coordinates = torch.tensor(np.stack([np.full(len(xi), second / W), xi], axis=1))
    with torch.no_grad():
        fields = network.predict_at(torch.tensor(np.asarray(x0, float)[None]), torch.tensor(signals[None]),
                                    coordinates)
    return fields[0, :, FIELD_NAMES.index("T")].numpy()


def predicted_full_grid_cold_spots(network, x0, moves, Pe, masked):
    """The cold spot of the DeepOPC's prediction at every second FULL_GRID_S of the window, after the solve:
    (len(FULL_GRID_S), 2) of (z cm, T K). The minimum of the predicted stage-1 temperature on
    COLD_SPOT_SEARCH_POINTS positions over stage 1 (the OPC's search range), refined by the vertex of the
    parabola through the coldest position and its two neighbours."""
    z = np.linspace(0.0, 100 * ReactorParameters().length_stage_1, COLD_SPOT_SEARCH_POINTS)
    spacing = z[1] - z[0]
    cold_spots = []
    for second in FULL_GRID_S:
        T = predicted_stage1_temperature(network, x0, moves, Pe, z, masked, second)
        i = int(np.argmin(T))
        if 0 < i < len(z) - 1 and T[i - 1] - 2 * T[i] + T[i + 1] > 0:
            shift = 0.5 * (T[i - 1] - T[i + 1]) / (T[i - 1] - 2 * T[i] + T[i + 1])       # in (-0.5, 0.5]
            cold_spots.append((z[i] + shift * spacing, T[i] - 0.25 * (T[i - 1] - T[i + 1]) * shift))
        else:                                                                            # at an end of stage 1
            cold_spots.append((z[i], T[i]))
    return np.array(cold_spots)





# =========================================================================== the study

def settings_dict():
    return {"controllers": CONTROLLERS, "scenarios": list(SCENARIOS), "deeponet": DEEPONET_MODEL, "narx": NARX_MODEL, "narx_coarse": NARX_COARSE_MODEL,
            "demand_schedule": DEMAND_SCHEDULE, "tracking_weight": TRACKING_WEIGHT, "window_s": 30,
            "seconds_per_move": int(round(60 * SAMPLING_TIME_MIN)), "evaluation_instants_s": list(EVALUATION_INSTANTS_S),
            "plant_nodes_per_stage": PLANT_NODES_PER_STAGE, "T_min": T_MIN,
            "R_term": R_TERM, "input_ranges": INPUT_RANGES, "scaling": SCALING, "duration_min": DURATION_MIN,
            "start_cold_spot_margin_K": START_COLD_SPOT_MARGIN_K,
            "scenario_definitions": {"nominal": "Pe = 1", "fault": "Pe = 1 for t < 1.5 min, then 0.6"}}


def main():
    (STUDY / "runs").mkdir(parents=True, exist_ok=True)
    study_file = STUDY / "study.json"
    study = json.loads(study_file.read_text()) if study_file.exists() else {"started": datetime.now().isoformat()}
    study["settings"] = settings_dict()
    study_file.write_text(json.dumps(study, indent=1))

    # the common start (computed once, reused after a restart)
    permeate = permeate_flow_function()
    start_file = STUDY / "start.npz"
    if start_file.exists():
        with np.load(start_file) as data:
            start = {key: data[key] for key in data.files}
        start["nominal_flow"] = float(start["nominal_flow"])
    else:
        log("finding the common start ...")
        inputs, state, cold_spot = find_start()
        start = {"inputs": inputs, "state": state, "nominal_flow": float(permeate(state, 1.0))}
        np.savez(start_file, **start)
        (STUDY / "start.json").write_text(json.dumps({"inputs": dict(zip(INPUT_NAMES, inputs.tolist())),
                                                      "cold_spot_K": cold_spot,
                                                      "nominal_flow_mol_min": start["nominal_flow"]}, indent=1))
    log(f"start: T_in {start['inputs'][2]:.2f} K, F_nom {start['nominal_flow']:.3e} mol/min")

    networks = {"deeponet": WindowDeepONetToCasadi(load_deeponet(HERE / "models" / DEEPONET_MODEL).double())}
    for name, model in NARX_MODELS.items():
        if name in CONTROLLERS:
            networks[name] = load_narx(HERE / "models" / model)
    objective = demand_objective_function(permeate, start["nominal_flow"])

    for name in CONTROLLERS:
        for scenario in SCENARIOS:
            stem = STUDY / "runs" / f"{name}_{scenario}"
            if stem.with_suffix(".npz").exists():
                log(f"{name} {scenario}: already done, skipped")
                continue
            log(f"{name} {scenario}: started {datetime.now():%Y-%m-%d %H:%M}")
            wall_start = time.time()
            try:
                result = run(name, scenario, start, networks, permeate, objective)
            except Exception:                                   # a failed run is logged; the next runs continue
                log(f"{name} {scenario}: FAILED\n{traceback.format_exc()}")
                continue
            np.savez(stem.with_suffix(".npz"), **result)
            summary = {"controller": name, "scenario": scenario, "wall_time_min": (time.time() - wall_start) / 60,
                       **metrics(result)}
            stem.with_suffix(".json").write_text(json.dumps(summary, indent=1))
            log(f"{name} {scenario}: done in {summary['wall_time_min']:.1f} min, H2 {summary['H2_produced_mmol']:.3f} "
                f"mmol, max violation {summary['max_violation_K']:.2f} K, {summary['failed_solves']} failed solves, "
                f"cold-spot mismatch at 6 s {summary['cold_spot_mismatch_6s_mean_K']:.2f} K mean, "
                f"{summary['cold_spot_mismatch_6s_max_K']:.2f} K max")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--controllers", nargs="+", choices=ALL_CONTROLLERS,
                        help="run only these controllers (default: CONTROLLERS)")
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), help="run only these scenarios")
    parser.add_argument("--r-term", nargs="+", metavar="INPUT=R",
                        help="input-change weights R_i instead of R_TERM, e.g. T_in=1e-4 P_in=0.1; own folder")
    arguments = parser.parse_args()
    if arguments.controllers:
        CONTROLLERS = arguments.controllers
    if arguments.scenarios:
        SCENARIOS = {name: SCENARIOS[name] for name in arguments.scenarios}
    for item in arguments.r_term or []:
        name, value = item.split("=")
        if name not in INPUT_RANGES:
            parser.error(f"--r-term: unknown input {name}")
        R_TERM[name] = float(value)
    if arguments.r_term:
        STUDY_NAME = study_name()
        STUDY = RESULTS / STUDY_NAME
    main()
