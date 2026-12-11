"""Tests of plot_paper_results: the data helpers behind the paper figures and tables (outlet concentrations, the
choice of the non-causal exploit step, the plant spline, the table writer)."""

import csv

import numpy as np
import pytest

import full_feedback_opc_full_window as study
import plot_paper_results as paper
from _deepOPC_full_window import plant_profile_index
from _physical_model import SPECIES, ReactorParameters

N = study.PLANT_NODES_PER_STAGE


def test_plant_spline_minimum_is_the_plant_cold_spot():
    """The plotted plant curve is the one whose minimum is study.plant_cold_spot."""
    spacing = 100 * ReactorParameters().length_stage_1 / N
    state = np.ones(16 * N)
    z_nodes = spacing * np.arange(1, N + 1)
    state[plant_profile_index("T", np.arange(N), N)] = 790.0 + 60.0 * np.exp(-z_nodes / 0.15) + 40.0 * z_nodes
    z_cold, T_cold = study.plant_cold_spot(state, 850.0)
    spline = paper.plant_stage1_spline(state, 850.0)
    z_fine = np.linspace(0.0, 2.0, 200001)
    assert z_fine[np.argmin(spline(z_fine))] == pytest.approx(z_cold, abs=1e-4)
    assert spline(z_fine).min() == pytest.approx(T_cold, abs=1e-6)


def test_write_table_writes_csv_markdown_and_latex(tmp_path):
    rows = [{"scenario": "nominal", "controller": "DeepOPC", "H2 produced [mmol]": 4.62812},
            {"scenario": "drift", "controller": "NARX MPC", "H2 produced [mmol]": 4.1}]
    paper.write_table(rows, tmp_path / "table")
    with open(tmp_path / "table.csv", encoding="utf-8") as file:
        read = list(csv.DictReader(file))
    assert [row["controller"] for row in read] == ["DeepOPC", "NARX MPC"]
    assert "| nominal | DeepOPC | 4.628 |" in (tmp_path / "table.md").read_text(encoding="utf-8")
    latex = (tmp_path / "table.tex").read_text(encoding="utf-8")
    assert "\\begin{tabular}{llr}" in latex and "drift & NARX MPC & 4.1 \\\\" in latex


def test_write_table_aligns_text_left_and_numbers_right(tmp_path):
    """A text column after the first two (the input-change penalty) is left-aligned in LaTeX, numbers right."""
    rows = [{"scenario": "nominal", "controller": "DeepOPC", "input-change penalty": "tuned R", "cost [-]": -82.9}]
    paper.write_table(rows, tmp_path / "table")
    assert "\\begin{tabular}{lllr}" in (tmp_path / "table.tex").read_text(encoding="utf-8")


def test_problem_sizes_match_the_ipopt_logs():
    """The problem sizes in the paper tables are those IPOPT reported in the console logs of the runs."""
    full = paper.deepopc_problem_size(30)
    assert (full["decision variables"], full["equality constraints"], full["inequality constraints"]) == (80, 60, 30)
    four = paper.deepopc_problem_size(4)
    assert (four["decision variables"], four["equality constraints"], four["inequality constraints"]) == (28, 8, 4)
    narx = paper.narx_problem_size()
    assert (narx["decision variables"], narx["equality constraints"], narx["temperature constraints"]) == \
        (9716, 9696, 500)
    coarse = paper.narx_problem_size(50)
    assert (coarse["decision variables"], coarse["equality constraints"], coarse["temperature constraints"]) == \
        (4916, 4896, 250)


def test_method_step_is_the_cold_spot_farthest_from_a_node():
    """The cold spot halfway between two nodes is chosen over cold spots on or near a node."""
    spacing = 100 * ReactorParameters().length_stage_1 / N
    result = {"controller_cold_spot_z_cm": spacing * np.array([2.0, 3.1, 4.5, 6.9])}
    assert paper.method_step(result) == 2


def test_write_table_uses_latex_headers_only_in_the_tex_file(tmp_path):
    """A LaTeX header replaces the column name in the .tex file; the .csv and .md keep the plain name."""
    paper.write_table([{"H2 [mmol]": 4.85}], tmp_path / "table", {"H2 [mmol]": "H$_2$ [mmol]"})
    assert "H$_2$ [mmol]" in (tmp_path / "table.tex").read_text(encoding="utf-8")
    assert "H2 [mmol]" in (tmp_path / "table.md").read_text(encoding="utf-8")


def test_coldest_node_is_the_minimum_over_the_stage1_temperatures_only():
    """Per time step the lowest stage-1 node temperature; stage-2 temperatures and other fields are not read."""
    states = np.full((2, 16 * N), 900.0)
    states[0, plant_profile_index("T", [3], N)[0]] = 781.0
    states[1, plant_profile_index("T", [N - 1], N)[0]] = 795.0
    states[:, plant_profile_index("T", [N + 2], N)[0]] = 700.0             # stage 2: must not be read
    states[:, plant_profile_index(SPECIES[0], [5], N)[0]] = 1.0            # a concentration: must not be read
    np.testing.assert_array_equal(paper.coldest_node({"states": states}), [781.0, 795.0])


def test_plot_until_failure_switches_to_dashed_at_the_first_failed_solve():
    """Solid over t_0 .. t_k, dashed over t_k .. t_K, where step k is the first failed solve; all solid without one."""
    fig, ax = paper.plt.subplots()
    result = {"time_min": np.arange(5.0), "success": np.array([True, True, False, True])}
    paper.plot_until_failure(ax, result, np.arange(5.0), "C0", "run")
    solid, dashed = ax.lines
    np.testing.assert_array_equal(solid.get_xdata(), [0, 1, 2])
    np.testing.assert_array_equal(dashed.get_xdata(), [2, 3, 4])
    assert solid.get_linestyle() == "-" and dashed.get_linestyle() == "--"
    ax.clear()
    paper.plot_until_failure(ax, {**result, "success": np.ones(4, bool)}, np.arange(5.0), "C0", "run")
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), np.arange(5.0))
    paper.plt.close(fig)


def test_paper_scenario_table_measures_the_violation_on_the_coldest_node(monkeypatch):
    """Rows for PAPER_SCENARIOS and the three controllers; violation from the coldest node at t_1 .. t_K only."""
    monkeypatch.setattr(paper, "run_metrics", lambda result: {"H2_produced_mmol": 1.0, "failed_solves": 0,
                                                              "solve_time_mean_s": 1.0, "iterations_mean": 5.0})
    states = np.full((4, 16 * N), 800.0)
    states[0, plant_profile_index("T", [2], N)[0]] = 700.0                  # t_0: not counted
    states[2, plant_profile_index("T", [2], N)[0]] = 778.5
    run = {"states": states}
    runs = {(c, s): run for s in paper.SCENARIOS for c in ("DeepOPC-masked", "NARX", "NARX-coarse")}
    rows = paper.paper_scenario_table(runs)
    assert [r["scenario"] for r in rows] == [s for s in paper.SCENARIOS for _ in range(3)]
    assert rows[0]["max. viol. [K]"] == pytest.approx(1.5) and rows[0]["violated steps"] == 1


class _AddOneNarx:
    """A stand-in NARX on a coarse grid: every one-second step adds 1 to the whole profile, and records the
    signals it received."""
    nodes_per_stage = N // 2

    def __init__(self):
        self.signals = []

    def predict_end(self, profile, signals):
        self.signals.append(signals.numpy().copy())
        return profile + 1.0


def test_narx_stage1_prediction_chains_six_seconds_from_the_previous_step_with_the_applied_input():
    """Solve k - 1 predicts t_k: 6 one-second steps from state k - 1 with input k - 1 and Pe k - 1; stage-1 T of the
    inlet and the n nodes of the NARX grid, at z = 0, dz, ..., n dz."""
    states = np.zeros((3, 16 * N))
    states[1, plant_profile_index("T", np.arange(N), N)] = 800.0 + np.arange(N)
    inputs = np.array([[0.0021, 0.0099, 850.0, 6.0], [0.0022, 0.0100, 860.0, 6.5], [0.0023, 0.0101, 870.0, 7.0]])
    result = {"states": states, "inputs": inputs, "Pe": np.array([1.0, 0.8, 0.6])}
    network = _AddOneNarx()
    z, T = paper.narx_stage1_prediction(network, result, 2, inputs[0])
    n = network.nodes_per_stage
    assert len(network.signals) == 6
    np.testing.assert_allclose(network.signals[0].ravel(), np.r_[inputs[1], 0.8])
    np.testing.assert_allclose(T[0], inputs[0, 2] + 6)                      # the inlet: the feed T of u_prev, + 6
    np.testing.assert_allclose(T[1:], 800.0 + np.arange(1, N, 2) + 6)        # every second plant node, + 6
    spacing = 100 * ReactorParameters().length_stage_1 / n
    np.testing.assert_allclose(z, spacing * np.arange(n + 1))
