"""Tests of plot_r_scaling: the study folders of the runs with scaled input-change weights."""

import full_feedback_opc_full_window as study
import plot_paper_results as paper
import plot_r_scaling


def test_factor_one_is_the_final_study():
    """R x1 is the folder of the paper runs."""
    assert plot_r_scaling.r_study_folder(1) == paper.FINAL_STUDY


def test_scaled_folders_carry_the_scaled_r_tag():
    """R x2 and R x10 change only the R tag of the folder name, formatted as the closed-loop script does it."""
    assert "_R1.67e+06_8.23e+04_0.000267_0.24_" in plot_r_scaling.r_study_folder(2)
    assert "_R8.33e+06_4.12e+05_0.00133_1.2_" in plot_r_scaling.r_study_folder(10)
    assert plot_r_scaling.r_study_folder(2).startswith(paper.FINAL_STUDY.split("_R")[0])


def test_every_curve_has_a_saved_run():
    """The run file of every curve exists (the figure is rebuilt from saved runs only)."""
    for _, controller, factor, _, _ in plot_r_scaling.CURVES:
        file = paper.RESULTS / plot_r_scaling.r_study_folder(factor) / "runs" / f"{controller}_{plot_r_scaling.SCENARIO}.npz"
        assert file.exists(), file
    assert study.T_MIN == 780.0
