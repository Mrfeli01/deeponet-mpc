"""Figures and tables of the paper from the saved closed-loop runs of full_feedback_opc_full_window.py.

Nothing is re-simulated: every figure and table is rebuilt from the run files (runs/<controller>_<scenario>.npz)
of FINAL_STUDY and from the trained models (models/). The metrics are recomputed from the runs with the study's
own metrics().

Runs used (all in FINAL_STUDY, the common start and the input-change weights R_TERM of the closed-loop script)
    DeepONet MPC         MaskedFullWindowExactPathConOPC (masked evaluation), the DeepONet trained on 60,000 runs,
                         objective and constraint every second 1 .. 30 s
    NARX MPC fine        the do-mpc MPC with the one-second NARX on the 100 plant nodes per stage
    NARX MPC coarse      the same with the NARX trained on every second node (50 nodes per stage)

Outputs in figures/ (each figure as .pdf and .png, each table as .csv, .md and .tex), sized for the IFAC page
(column 87.5 mm, text width 180 mm)
    paper_method                 Fig. 2: the exact spatial path constraint at one nominal step: the predicted
                                 stage-1 profile at t_k + 6 s, the grid nodes a grid-based MPC constrains, and the
                                 cold spot (z*, T*)
    paper_scenarios              Fig. 3: one row per scenario: H2 permeate flow vs demand, coldest plant node vs
                                 T_min, fouling factor Pe; dashed from the first failed solve on
    paper_cold_spot_comparison   Fig. 4: one panel per controller in the fault scenario, each at the step with its
                                 coldest plant node: the plant's stage-1 temperature (nodes and spline) against the
                                 controller's prediction made 6 s before
    table_paper_comparison       Table 1: model size, training runs, accuracy, size of the optimization problem,
                                 mean and maximum solve time (nominal)
    table_paper_scenarios        Table 2: per scenario: H2 produced, constraint violation at the coldest plant node,
                                 failed solves, mean solve time and iterations
Fig. 5 (masked against unmasked with a scaled R) is made by plot_r_scaling.py.

    uv run python plot_paper_results.py
"""

import csv
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import torch
from scipy.interpolate import CubicSpline

import full_feedback_opc_full_window as study
from _deepO_window_lib import load_model as load_deeponet
from _deepOPC_full_window import INPUT_NAMES, plant_profile_index
from _physical_model import FIELD_NAMES, ReactorParameters

matplotlib.use("Agg")
import matplotlib.pyplot as plt                # noqa: E402
import scienceplots                            # noqa: E402,F401

plt.style.use("science")                       # every figure of the paper: SciencePlots, set with LaTeX

HERE = Path(__file__).resolve().parent
RESULTS, OUTPUT = HERE / "results", HERE / "figures"


# =========================================================================== settings

# the closed-loop runs of all three controllers (the folder name written by full_feedback_opc_full_window.py)
FINAL_STUDY = ("full_feedback_study_full_window_p50_60000runs_Tmin780_win30s_eval30_9min_demand_"
               "R8.33e+05_4.12e+04_0.000133_0.12_w100_plant200_thread")

SCENARIOS = ("nominal", "fault")          # one row each in paper_scenarios and table_paper_scenarios
CONTROLLERS = ("DeepOPC-masked", "NARX", "NARX-coarse")

# names of the controllers in the figures and tables, and their colours (DeepOPC-window: the unmasked controller of
# plot_r_scaling.py)
LABELS = {"DeepOPC-masked": "DeepONet MPC", "NARX": "NARX MPC fine", "NARX-coarse": "NARX MPC coarse"}
COLORS = {"DeepOPC-masked": "C2", "DeepOPC-window": "C0", "NARX": "C1", "NARX-coarse": "C4"}

DPI = 300

# figure sizes: widths of the IFAC page (ifacconf.cls: \textwidth 180 mm, \columnsep 5 mm), heights in inches
PAPER_COLUMN_IN = 87.5 / 25.4             # one column, inches
PAPER_TEXT_IN = 180.0 / 25.4              # both columns (figure*), inches
PAPER_METHOD_HEIGHT_IN = 1.3              # paper_method
PAPER_SCENARIOS_HEIGHT_IN = 2.1           # paper_scenarios, two rows
SCENARIO_LABEL_GAP_PT = 3.0               # paper_scenarios: gap between the bold scenario name and the axis title
PAPER_COMPARISON_HEIGHT_IN = 2.0          # paper_cold_spot_comparison, three panels in one column

PAPER_METHOD_SCENARIO = "nominal"         # paper_method shows one step of this DeepONet MPC run (method_step)
PAPER_COMPARISON_SCENARIO = "fault"       # paper_cold_spot_comparison shows this scenario
PAPER_COMPARISON_CONTROLLERS = CONTROLLERS

COMPARISON_SCENARIO = "nominal"           # Table 1 solve times: the scenario in which every solve converged

# size of the optimization problems, as reported by IPOPT in the console logs of the runs
N_MOVES = 5                               # input moves per horizon (30 s / 6 s), all controllers
N_INPUTS = len(INPUT_NAMES)               # manipulated inputs

# LaTeX headers of the paper tables (symbols as in the text)
PAPER_LATEX_HEADERS = {"H2 [mmol]": r"H$_2$ [mmol]", "T RMSE [K]": r"$T$ RMSE [K]", "T bounds": r"$T$ bounds",
                       "violated steps": "viol.\\ steps", "max. viol. [K]": r"max.\ viol.\ [K]"}


# =========================================================================== data

def load_run(folder, controller, scenario):
    """One saved run as a dict of arrays (see full_feedback_opc_full_window.run)."""
    with np.load(RESULTS / folder / "runs" / f"{controller}_{scenario}.npz") as data:
        return {key: data[key] for key in data.files}


def coldest_node(result):
    """The temperature of the coldest stage-1 plant node at every t_k"""
    n = study.PLANT_NODES_PER_STAGE
    return result["states"][:, plant_profile_index("T", np.arange(n), n)].min(axis=1)


def run_metrics(result):
    """The study's metrics of one run (closed-loop cost, H2, violation, solve time, iterations, criteria)."""
    return study.metrics(result)


# =========================================================================== tables

def write_table(rows, stem, latex_headers=None):
    """rows (list of dicts with the same keys) as <stem>.csv, .md and .tex (numbers with 4 significant digits).
    latex_headers: {column: LaTeX header} used in the .tex file instead of the plain column name"""
    latex_headers = latex_headers or {}
    columns = list(rows[0])
    with open(stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    text = lambda value: f"{value:.4g}" if isinstance(value, float) else str(value)
    markdown = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    markdown += ["| " + " | ".join(text(row[c]) for c in columns) + " |" for row in rows]
    stem.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    alignment = "".join("l" if isinstance(rows[0][c], str) else "r" for c in columns)   # text left, numbers right
    latex = ["\\begin{tabular}{" + alignment + "}", "\\hline",
             " & ".join(latex_headers.get(c, c.replace("_", "\\_").replace("%", "\\%")) for c in columns) + " \\\\",
             "\\hline"]
    latex += [" & ".join(text(row[c]) for c in columns) + " \\\\" for row in rows]
    latex += ["\\hline", "\\end{tabular}"]
    stem.with_suffix(".tex").write_text("\n".join(latex) + "\n", encoding="utf-8")


def deepopc_problem_size(n_instants):
    """Size of the DeepOPC's optimization problem with J evaluation instants: the N_MOVES x N_INPUTS input moves and
    (xi*_j, T*_j) per instant; equality constraints T*_j = G_T and dG_T/dxi = 0, the curvature inequality
    d2G_T/dxi2 >= c, and the bound T*_j >= T_min (_deepOPC_full_window.py; IPOPT reports 80 / 60 / 30 for J = 30)."""
    return {"decision variables": N_MOVES * N_INPUTS + 2 * n_instants, "equality constraints": 2 * n_instants,
            "inequality constraints": n_instants, "temperature constraints": n_instants}


def narx_problem_size(nodes_per_stage=study.PLANT_NODES_PER_STAGE):
    """Size of the NARX MPC's problem (do-mpc, multiple shooting) on a grid of n nodes per stage: the stored profile
    (16 (n + 1) values) at the start and the N_MOVES move instants and the input moves; the model equations as
    equality constraints; T >= T_min as bounds on the n stage-1 nodes at every move instant (IPOPT reports
    9716 / 9696 / 500 for n = 100, the NARX MPC fine, and 4916 / 4896 / 250 for n = 50, the NARX MPC coarse)."""
    n_states = 16 * (nodes_per_stage + 1)
    return {"decision variables": (N_MOVES + 1) * n_states + N_MOVES * N_INPUTS,
            "equality constraints": (N_MOVES + 1) * n_states, "inequality constraints": 0,
            "temperature constraints": nodes_per_stage * N_MOVES}


def training_runs(model_folder):
    """Number of training runs of a model: the sum of the run counts in the names of its training folders
    (network.json; e.g. train_n100_20000traj_..., written by data_generation_parallel.py), so that the table needs
    no training data."""
    description = json.loads((HERE / "models" / model_folder / "network.json").read_text())
    return sum(int(re.search(r"_(\d+)traj_", folder).group(1)) for folder in description["training_folders"])


def model_facts(model_folder):
    """Parameters and the temperature RMSE over 30 s windows restarted from the true profile (evaluation.json)."""
    evaluation = json.loads((HERE / "models" / model_folder / "evaluation.json").read_text())
    return evaluation["n_parameters"], evaluation["restarted_rmse_per_field"]["T"]


def paper_comparison_table(runs):
    """DeepOPC against the NARX MPC fine and coarse: model size, training runs, accuracy (T RMSE over 30 s windows restarted from the
    true profile, the NARX chained 30 times), size of the optimization problem (decision variables, equality
    constraints, temperature bounds), mean and maximum solve time in COMPARISON_SCENARIO."""
    rows = []
    for controller, model, size in (("DeepOPC-masked", study.DEEPONET_MODEL, deepopc_problem_size(30)),
                                    ("NARX", study.NARX_MODEL, narx_problem_size()),
                                    ("NARX-coarse", study.NARX_COARSE_MODEL, narx_problem_size(50))):
        parameters, rmse = model_facts(model)
        solve_times = runs[(controller, COMPARISON_SCENARIO)]["solve_time_s"]
        rows.append({"controller": LABELS[controller], "parameters": parameters,
                     "training runs": training_runs(model), "T RMSE [K]": round(float(rmse), 2),
                     "variables": size["decision variables"], "equalities": size["equality constraints"],
                     "T bounds": size["temperature constraints"], "solve time [s]": round(float(np.mean(solve_times)), 1),
                     "max. solve time [s]": round(float(np.max(solve_times)), 1)})
    return rows


def paper_scenario_table(runs):
    """Per scenario of SCENARIOS, DeepOPC, NARX and coarse NARX MPC: H2 produced, maximum violation and
    number of steps with a violation of the coldest stage-1 plant node at t_1 .. t_K, failed solves (IPOPT not
    converged), mean solve time and iterations over all 90 steps (rounded for the paper)."""
    rows = []
    for scenario in SCENARIOS:
        for controller in CONTROLLERS:
            result = runs[(controller, scenario)]
            m = run_metrics(result)
            violation = np.maximum(0.0, study.T_MIN - coldest_node(result)[1:])
            rows.append({"scenario": scenario, "controller": LABELS[controller],
                         "H2 [mmol]": round(m["H2_produced_mmol"], 2), "max. viol. [K]": round(float(violation.max()), 2),
                         "violated steps": int(np.sum(violation > 0)),
                         "failed solves": int(m["failed_solves"]), "solve time [s]": round(m["solve_time_mean_s"], 1),
                         "iterations": round(m["iterations_mean"], 1)})
    return rows


# =========================================================================== figure helpers

def shade_tracking(ax):
    """Grey background during the two tracking phases of the demand schedule."""
    for start, end, mode, _ in study.DEMAND_SCHEDULE:
        if mode == "track":
            ax.axvspan(start, end, color="0.92", zorder=0, lw=0)


def plot_demand(ax, result):
    """The demand F_ref of the tracking phases, mmol/min (nothing during the maximisation phases)."""
    reference = np.where(result["demand"][:, 1] > 0, result["demand"][:, 2], np.nan)
    ax.step(result["time_min"], 1e3 * reference, where="post", color="k", ls="--", lw=0.8,
            label=r"demand $F_\mathrm{ref}$")                  # black dashed: distinct from the red T_min line


def save(fig, name):
    """The figure as figures/<name>.pdf and .png."""
    for suffix in ("pdf", "png"):
        fig.savefig(OUTPUT / f"{name}.{suffix}", dpi=DPI)
    plt.close(fig)


def plant_stage1_spline(state, T_in):
    """The plant's stage-1 temperature as the cubic spline through the inlet (feed T_in at z = 0) and the 100
    stage-1 nodes (node k at k dz), the same curve whose minimum is the plant cold spot (study.plant_cold_spot)."""
    n = study.PLANT_NODES_PER_STAGE
    spacing = 100 * ReactorParameters().length_stage_1 / n
    temperature = state[plant_profile_index("T", np.arange(n), n)]
    return CubicSpline(spacing * np.arange(n + 1), np.r_[T_in, temperature])


def narx_stage1_prediction(network, result, k, start_inputs):
    """The NARX MPC's prediction of the stage-1 temperature at t_k, made by the solve at t_k-1 (6 s before):
    the NARX chained 6 x 1 s from the profile the controller received at t_k-1 (on its own grid) with the input
    applied over [t_k-1, t_k] (the first move of that solve). Returns z (cm) and T (K) of the stage-1 inlet and
    its n nodes, (n + 1,) each. Reproduces the stored predicted cold spot (coldest node) of every converged solve.
    (The NARX runs store only that cold spot, not the predicted profile.)"""
    n, j = network.nodes_per_stage, k - 1
    u_prev = result["inputs"][j - 1] if j > 0 else start_inputs
    profile = torch.as_tensor(study.controller_profile(result["states"][j], u_prev, result["Pe"][j], n))[None]
    signals = torch.as_tensor(np.r_[result["inputs"][j], result["Pe"][j]])[None, None]    # [u (4), Pe] of 1 s
    with torch.no_grad():
        for _ in range(int(round(60 * study.SAMPLING_TIME_MIN))):                   # 6 seconds
            profile = network.predict_end(profile, signals)
    stage1_T = FIELD_NAMES.index("T") * (n + 1) + np.arange(n + 1)                 # [stage 1][T][point 0 .. n]
    spacing = 100 * ReactorParameters().length_stage_1 / n
    return spacing * np.arange(n + 1), profile[0].numpy()[stage1_T]


def start_profile(result, k, start_inputs):
    """The stored profile the controller received at step k (plant state, last applied inputs, Pe)."""
    u_prev = result["inputs"][k - 1] if k > 0 else start_inputs
    return study.stored_profile(result["states"][k], u_prev, result["Pe"][k])


def two_line_label(first, second):
    """An axis label in two centred lines, set as one LaTeX tabular"""
    return r"\begin{tabular}{c}" + first + r"\\[1pt]" + second + r"\end{tabular}"


def plot_until_failure(ax, result, values, color, label):
    """values over time, solid up to the first failed IPOPT solve at t_k and dashed from t_k on"""
    t = result["time_min"]
    failed = np.flatnonzero(~result["success"].astype(bool))
    k = failed[0] if failed.size else len(t) - 1
    ax.plot(t[:k + 1], values[:k + 1], color=color, lw=0.9, label=label)
    ax.plot(t[k:], values[k:], color=color, lw=0.9, ls="--")


# =========================================================================== figures

def method_step(result):
    """The step of a DeepOPC run whose predicted cold spot (6 s) lies farthest from the nearest grid node (node k at
    k dz, the inlet at z = 0): the case where a constraint on the nodes misses the minimum most."""
    spacing = 100 * ReactorParameters().length_stage_1 / study.PLANT_NODES_PER_STAGE
    z = result["controller_cold_spot_z_cm"]
    distance = np.abs(z - spacing * np.round(z / spacing))
    return int(np.argmax(distance))


def plot_paper_method(runs, start_inputs, network):
    """Method figure: the exact spatial path constraint at one step of the DeepOPC run (method_step). The stage-1
    temperature predicted for t_k + 6 s over the whole reforming stage, the grid nodes on which a grid-based MPC
    imposes T >= T_min, and the cold spot (xi*, T*) on which the DeepOPC imposes it."""
    result = runs[("DeepOPC-masked", PAPER_METHOD_SCENARIO)]
    k = method_step(result)
    plan, Pe = result["predicted_inputs"][k], result["Pe"][k]
    x0 = start_profile(result, k, start_inputs)
    n = study.PLANT_NODES_PER_STAGE
    length_cm = 100 * ReactorParameters().length_stage_1
    z = np.linspace(0.0, length_cm, 2001)
    z_nodes = length_cm / n * np.arange(1, n + 1)
    T = study.predicted_stage1_temperature(network, x0, plan, Pe, z, masked=True)
    T_nodes = study.predicted_stage1_temperature(network, x0, plan, Pe, z_nodes, masked=True)

    fig, ax = plt.subplots(figsize=(PAPER_COLUMN_IN, PAPER_METHOD_HEIGHT_IN), layout="constrained")
    ax.plot(z, T, color="k", lw=0.9, label="DeepONet prediction")
    ax.plot(z_nodes, T_nodes, "o", ms=1.6, color="C1", label=f"grid nodes ({n} bounds)")
    ax.plot(result["controller_cold_spot_z_cm"][k], result["controller_cold_spot_T"][k], "*", ms=8, color="C2",
            label=r"cold spot $(z^*, T^*)$ (1 bound)")
    ax.set_xlabel(r"position $z$ in the reforming stage [cm]", fontsize=7)
    ax.set_ylabel(r"$T$ [K]", fontsize=7)
    ax.legend(fontsize=6, loc="lower right")
    ax.tick_params(labelsize=6)
    print(f"paper_method: {PAPER_METHOD_SCENARIO} step k = {k}")
    save(fig, "paper_method")


def plot_paper_scenarios(runs):
    """DeepOPC, NARX and coarse NARX MPC, one row per scenario of SCENARIOS: H2 permeate flow vs demand (left),
    coldest stage-1 plant node vs T_min (middle), both dashed from the first failed solve on, and the fouling factor
    Pe of the scenario (right, the same for all controllers). Shaded: the tracking phases."""
    controllers = ("NARX", "NARX-coarse", "DeepOPC-masked")
    fig, axes = plt.subplots(len(SCENARIOS), 3, figsize=(PAPER_TEXT_IN, PAPER_SCENARIOS_HEIGHT_IN),
                             sharex=True, sharey="col", layout="constrained")
    for row, scenario in enumerate(SCENARIOS):
        for controller in controllers:
            result, color, label = runs[(controller, scenario)], COLORS[controller], LABELS[controller]
            plot_until_failure(axes[row, 0], result, 1e3 * result["permeate_flow"], color, label)
            plot_until_failure(axes[row, 1], result, coldest_node(result), color, label)
        plot_demand(axes[row, 0], runs[("DeepOPC-masked", scenario)])
        axes[row, 1].axhline(study.T_MIN, color="C3", lw=0.8, label=r"$T_\mathrm{min}$")
        fouling = runs[("DeepOPC-masked", scenario)]
        axes[row, 2].step(fouling["time_min"][:-1], fouling["Pe"], where="post", color="k", lw=0.9)
        axes[row, 0].set_ylabel(two_line_label(r"$F_\mathrm{H_2}$", "[mmol/min]"), fontsize=7)

        axes[row, 0].annotate(rf"\textbf{{{scenario}}}", xy=(0.0, 0.5), xycoords=axes[row, 0].yaxis.label,
                              xytext=(-SCENARIO_LABEL_GAP_PT, 0), textcoords="offset points", rotation=90,
                              ha="right", va="center", fontsize=7)
        axes[row, 1].set_ylabel(two_line_label("coldest node", r"$T$ [K]"), fontsize=7)
        axes[row, 2].set_ylabel(r"$\mathrm{Pe}$ [-]", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("time [min]", fontsize=7)
    axes[0, 2].set_ylim(0.55, 1.05)
    for ax in axes.ravel():
        ax.tick_params(labelsize=6)
        shade_tracking(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    extra_handles, _ = axes[0, 1].get_legend_handles_labels()
    failed_handle, = axes[0, 1].plot([], [], color="0.4", lw=0.9, ls="--")
    fig.legend(handles + extra_handles[-1:] + [failed_handle],
               labels + [r"$T_\mathrm{min}$", "after first failed solve"],
               loc="outside upper center", ncol=6, fontsize=6)
    save(fig, "paper_scenarios")


def plot_paper_cold_spot_comparison(runs, narx_networks, start_inputs):
    """One panel per controller of PAPER_COMPARISON_CONTROLLERS in PAPER_COMPARISON_SCENARIO, each at the step t_k
    with its coldest plant node: the plant's stage-1 temperature (inlet and nodes as dots, the spline through
    them solid) and the controller's prediction of it made at t_k-1: the DeepOPC's continuous (dashed)
    prediction, the NARX's predicted nodes (rings, narx_stage1_prediction). narx_networks: controller
    name -> NarxStep."""
    spacing = 100 * ReactorParameters().length_stage_1 / study.PLANT_NODES_PER_STAGE
    z_fine = np.linspace(0.0, study.SNAPSHOT_LENGTH_CM, 400)
    z_nodes = spacing * np.arange(int(study.SNAPSHOT_LENGTH_CM / spacing) + 1)
    fig, axes = plt.subplots(1, len(PAPER_COMPARISON_CONTROLLERS), figsize=(PAPER_COLUMN_IN, PAPER_COMPARISON_HEIGHT_IN),
                             sharey=True, layout="constrained")

    fig.get_layout_engine().set(w_pad=0.01, wspace=0.06)
    for ax, controller in zip(axes, PAPER_COMPARISON_CONTROLLERS):
        result, color = runs[(controller, PAPER_COMPARISON_SCENARIO)], COLORS[controller]
        k = int(np.argmin(coldest_node(result)[1:])) + 1                # the step with the coldest plant node
        state, T_in = result["states"][k], result["inputs"][k - 1][2]
        temperature = state[plant_profile_index("T", np.arange(study.PLANT_NODES_PER_STAGE),
                                                study.PLANT_NODES_PER_STAGE)]
        # the plant: the inlet and its nodes, and the spline through them
        ax.plot(z_nodes, np.r_[T_in, temperature[:len(z_nodes) - 1]], "o", color="k", ms=2.0, zorder=4)
        ax.plot(z_fine, plant_stage1_spline(state, T_in)(z_fine), color="k", lw=0.9)
        # the controller's prediction of the same profile, made 6 s before
        if controller in narx_networks:
            z_pred, T_pred = narx_stage1_prediction(narx_networks[controller], result, k, start_inputs)
            shown = z_pred <= study.SNAPSHOT_LENGTH_CM
            ax.plot(z_pred[shown], T_pred[shown], "o", mfc="none", mec=color, mew=0.7, ms=4.0, zorder=6)
        else:
            ax.plot(result["predicted_stage1_z_cm"], result["predicted_stage1_T_6s"][k - 1], color=color, lw=0.9,
                    ls="--")
        ax.axhline(study.T_MIN, color="C3", lw=0.8)
        ax.set_title(f"{LABELS[controller]}\n$t$ = {result['time_min'][k]:.1f} min", fontsize=6)
        ax.set_xlim(0, study.SNAPSHOT_LENGTH_CM)
        ax.set_xticks([0.0, 0.5, 1.0], ["0", "0.5", "1"])
        ax.set_xlabel(r"$z$ [cm]", fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0].set_ylim(study.T_MIN - 4, study.T_MIN + 30)
    axes[0].set_ylabel(r"$T$ [K]", fontsize=7)
    legend = [plt.Line2D([], [], ls="none", marker="o", color="k", ms=2.0, label="plant nodes"),
              plt.Line2D([], [], color="k", lw=0.9, label="plant (interpolated spline)"),
              plt.Line2D([], [], color="0.4", lw=0.9, ls="--", label="DeepONet prediction 6 s before"),
              plt.Line2D([], [], ls="none", marker="o", mfc="none", mec="0.4", mew=0.7, ms=4.0,
                         label="NARX prediction 6 s before"),
              plt.Line2D([], [], color="C3", lw=0.8, label=r"$T_\mathrm{min}$")]
    fig.legend(handles=legend, fontsize=5.5, loc="outside upper center", ncol=3)
    save(fig, "paper_cold_spot_comparison")


# =========================================================================== all outputs

if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs = {(controller, scenario): load_run(FINAL_STUDY, controller, scenario)
            for controller in CONTROLLERS for scenario in SCENARIOS}
    narx_networks = {name: study.load_narx(HERE / "models" / model).double().eval()
                     for name, model in study.NARX_MODELS.items()}
    network = load_deeponet(HERE / "models" / study.DEEPONET_MODEL).double().eval()
    with np.load(RESULTS / FINAL_STUDY / "start.npz") as data:
        start_inputs = data["inputs"]

    plot_paper_method(runs, start_inputs, network)                              # Fig. 2
    plot_paper_scenarios(runs)                                                  # Fig. 3
    plot_paper_cold_spot_comparison(runs, narx_networks, start_inputs)          # Fig. 4
    write_table(paper_comparison_table(runs), OUTPUT / "table_paper_comparison", PAPER_LATEX_HEADERS)   # Table 1
    write_table(paper_scenario_table(runs), OUTPUT / "table_paper_scenarios", PAPER_LATEX_HEADERS)      # Table 2
    print(f"figures and tables written to {OUTPUT}")
