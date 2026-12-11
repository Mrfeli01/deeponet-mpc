"""Masked against unmasked DeepOPC in the fault scenario, with the input-change weights R_TERM scaled up for the
unmasked controller: can a larger R replace masking?

Fig. 5 of the paper, with the width and fonts of the other paper figures (one IFAC column, plot_paper_results.py).
It is rebuilt from the saved runs only, nothing is re-simulated: the plant cold spot over time against T_min, failed
solves of the unmasked controllers marked.

Runs used (all DeepOPC with the 60,000-run p50 DeepONet, fault scenario, the common start of FINAL_STUDY)
    masked, R x1        MaskedFullWindowExactPathConOPC, R_TERM                        FINAL_STUDY
    unmasked, R x1      FullWindowExactPathConOPC, R_TERM                              FINAL_STUDY
    unmasked, R x2      FullWindowExactPathConOPC, 2 R_TERM                            r_study_folder(2)
    unmasked, R x10     FullWindowExactPathConOPC, 10 R_TERM                           r_study_folder(10)

How the scaled runs are made: copy start.npz and start.json of FINAL_STUDY into the new
folder (so that all runs share the start), then, e.g. for R x2,
    uv run python full_feedback_opc_full_window.py --controllers DeepOPC-window --scenarios fault \
        --r-term F_EtOH=1666666.66 F_H2O=82304.526 T_in=0.00026666666 P_in=0.24

Output in figures/: paper_r_scaling.pdf and .png

    uv run python plot_r_scaling.py
"""

import full_feedback_opc_full_window as study
import plot_paper_results as paper              # also sets the SciencePlots style ("science")

plt = paper.plt


# =========================================================================== settings

# the curves: (label, controller, factor on R_TERM, colour, line style); colours of the masked and unmasked R x1
# runs as in the paper figures (plot_paper_results.COLORS)
CURVES = [
    (r"unmasked, $1 \times R$", "DeepOPC-window", 1, paper.COLORS["DeepOPC-window"], "-"),
    (r"masked, $1 \times R$", "DeepOPC-masked", 1, paper.COLORS["DeepOPC-masked"], "-"),
    (r"unmasked, $2 \times R$", "DeepOPC-window", 2, "C4", "-."),
    (r"unmasked, $10 \times R$", "DeepOPC-window", 10, "C1", "--"),
]
SCENARIO = "fault"
HEIGHT_IN = 1.5                           # figure height in inches (one panel; width: one IFAC column)
FONT_SIZE = 7                             # axis labels and panel titles, as in the paper figures
TICK_SIZE = 6
LEGEND_SIZE = 5


# =========================================================================== data

def r_study_folder(factor):
    """The study folder of the runs with R_TERM scaled by factor: FINAL_STUDY with the R tag of the scaled weights,
    formatted as full_feedback_opc_full_window does it (three significant digits, inputs in INPUT_RANGES order)."""
    def tag(scale):
        return "R" + "_".join(f"{scale * study.R_TERM.get(name, 0.0):.3g}" for name in study.INPUT_RANGES)
    assert tag(1) in paper.FINAL_STUDY, "R_TERM of the closed-loop script no longer matches FINAL_STUDY"
    return paper.FINAL_STUDY.replace(tag(1), tag(factor))


def load_curves():
    """The saved run of every curve, in the order of CURVES."""
    return [paper.load_run(r_study_folder(factor), controller, SCENARIO) for _, controller, factor, _, _ in CURVES]


# =========================================================================== figure

def plot_r_scaling(results):
    """Plant cold spot over time with the failed solves marked; one curve per run."""
    fig, ax = plt.subplots(figsize=(paper.PAPER_COLUMN_IN, HEIGHT_IN), layout="constrained")
    for (label, _, _, color, style), result in zip(CURVES, results):
        ax.plot(result["time_min"], result["plant_cold_spot_T"], color=color, ls=style, lw=0.9, label=label)
        failed = ~result["success"].astype(bool)                # one flag per step; the cold spot has K + 1 values
        ax.plot(result["time_min"][1:][failed], result["plant_cold_spot_T"][1:][failed], "x", ms=3, color=color)
    ax.plot([], [], "x", ms=3, color="k", label="failed solve")   # legend entry only
    ax.axhline(study.T_MIN, color="C3", lw=0.8, label=r"$T_\mathrm{min}$")

    ax.set_ylabel(r"plant cold spot $T$ [K]", fontsize=FONT_SIZE)
    ax.set_xlabel("time [min]", fontsize=FONT_SIZE)
    # the legend above the axes: inside, it would cover the unmasked curve, which spans the whole T range
    ax.legend(fontsize=LEGEND_SIZE, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    paper.shade_tracking(ax)
    ax.tick_params(labelsize=TICK_SIZE)
    paper.save(fig, "paper_r_scaling")


if __name__ == "__main__":
    paper.OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_r_scaling(load_curves())
    print(f"paper_r_scaling written to {paper.OUTPUT}")
