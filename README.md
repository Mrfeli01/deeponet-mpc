# Deep operator based predictive control with exact spatial path constraints

Code, trained models and closed-loop results of the paper

> Felix Brabender, Mateo Arcila-Osorio, Sergio Lucia, Carlos Ocampo-Martinez.
> *Deep operator based predictive control with exact spatial path constraints.*
> Submitted to IFAC NMPC 2027.

Every figure and table of the paper can be rebuilt from this repository.

## Idea

Spatially distributed processes, such as tubular reactors, often have to satisfy a constraint along their whole
spatial coordinate, for example a temperature that must stay above a bound everywhere in the reactor. An MPC with
a grid-based prediction model (here a NARX network) imposes such a constraint at every grid node, so the predicted
states at all nodes become decision variables, and the profile between the nodes stays unconstrained.

This repository uses a **deep operator network (DeepONet)** as the prediction model instead. One evaluation predicts
the state over the whole 30 s horizon at any time and any position, so

- **no predicted state is a decision variable** of the optimization problem,
- the path constraint is imposed **exactly at its extremum**: the position and the value of the cold spot become
  decision variables, and one bound per prediction time replaces the bounds at all grid nodes, independently of
  any spatial grid,
- a **masked evaluation** of the DeepONet: the prediction at a time only sees the
  input moves applied up to that time, so the optimizer cannot exploit a dependence of early predictions on later
  moves.

The case study is the ethanol steam reforming membrane reactor of the
[SSMR benchmark](https://github.com/arcmateo/SSMR_Benchmark), with a lower bound of 780 K on the temperature of the
reforming stage (its cold spot). The DeepONet MPC is compared with a NARX MPC on the plant grid (100 nodes per stage)
and on a coarser grid (50 nodes per stage), in a nominal and a fault scenario (membrane fouling).

## Repository contents

### Scripts (run in this order to reproduce everything)

| Script | What it does | Output |
|---|---|---|
| `data_generation_parallel.py` | Simulates the training and validation runs with the physical model (100 nodes per stage, 15 min runs, profile stored every 1 s, inputs moving every 6 s), on all CPU cores | `train_data/` |
| `deepO_window_training.py` | Trains the 30 s window DeepONet and evaluates its open-loop error | `models/deeponet_.../` |
| `narx_window_training.py` | Trains the one-second NARX (fine grid); with `--node-stride 2` the NARX on the coarse grid | `models/narx_.../` |
| `full_feedback_opc_full_window.py` | Runs the closed loops: masked and unmasked DeepONet MPC, fine and coarse NARX MPC, nominal and fault scenario, plant simulated with the physical model | `results/<study>/runs/` |
| `plot_paper_results.py` | Figures 2, 3, 4 and Tables 1, 2 of the paper, from the saved runs and models | `figures/` |
| `plot_r_scaling.py` | Figure 5 (masked controller against the unmasked one with larger input penalties) | `figures/` |

### Library modules

| Module | Content |
|---|---|
| `_physical_model.py` | The reactor model (method of lines, CasADi), plant integrator and the generator of the random input signals |
| `_deepO_window_lib.py` | The window DeepONet (PyTorch), the window data, training, open-loop evaluation and storage |
| `_narx_window_lib.py` | The one-second NARX network and its storage |
| `_torch2do_mpc.py` | Translation of the trained networks into CasADi: the (masked) DeepONet prediction with the cold-spot terms, and the NARX as a do-mpc model |
| `_deepOPC_full_window.py` | The DeepONet MPC with the exact cold-spot constraint (`FullWindowExactPathConOPC`) and its masked version (`MaskedFullWindowExactPathConOPC`), solved with IPOPT |
| `_narx_mpc_full_window.py` | The NARX MPC benchmark (do-mpc), with the temperature bound on all nodes of its grid |

### Data in the repository

| Folder | Content |
|---|---|
| `models/` | The three trained networks of the paper (DeepONet, fine NARX, coarse NARX): weights, architecture and evaluation |
| `results/` | The closed-loop runs behind the paper (`.npz` per controller and scenario) and the common start state |
| `figures/` | The figures and tables of the paper, as produced by the two plot scripts |
| `tests/` | Tests of all modules (`uv run pytest`) |

The training data (about 330 GB) are not included; `data_generation_parallel.py` regenerates them with the same
seeds.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                  # creates .venv with the locked dependencies
uv run pytest            # runs the tests (about 2 min)
```

**PyTorch.** `pyproject.toml` installs the CUDA 12.4 build of PyTorch from the PyTorch index. On a machine without
an NVIDIA GPU, delete the tables `[tool.uv.sources]` and `[[tool.uv.index]]` in `pyproject.toml` to get the CPU
build. A GPU is only needed for training; the closed loops and the figures run on the CPU.

**IPOPT with MA57.** All MPCs solve their problems with IPOPT and the linear solver MA57 from the
[HSL library](https://www.hsl.rl.ac.uk/ipopt/), which is not installed by uv. Obtain CoinHSL (free for
academic use) and put the folder with `libhsl` (`libhsl.dll` on Windows, `libhsl.so` on Linux) on the library path
(`PATH` on Windows, `LD_LIBRARY_PATH` on Linux), so that CasADi's IPOPT finds it. With another linear solver
(e.g. `"ipopt.linear_solver": "mumps"` in `_deepOPC_full_window._default_ipopt_options`) the problems are the same,
but solve times and iterates can differ from the paper.

**LaTeX.** The figures use the SciencePlots style with LaTeX text rendering, so a LaTeX installation (e.g. TeX Live
or MiKTeX) must be on the path for the two plot scripts.

## Reproducing the paper

The models and the closed-loop runs are included, so the figures and tables can be rebuilt directly:

```bash
uv run python plot_paper_results.py      # Figs. 2-4, Tables 1-2  -> figures/
uv run python plot_r_scaling.py          # Fig. 5                 -> figures/
```

To reproduce the whole chain from scratch:

```bash
# 1. data: validation and the three training sets of 20,000 runs (validation, train, train2, train3)
uv run python data_generation_parallel.py all

# 2. networks
uv run python deepO_window_training.py
uv run python narx_window_training.py                    # fine NARX, 100 nodes per stage
uv run python narx_window_training.py --node-stride 2    # coarse NARX, 50 nodes per stage

# 3. closed loops (runs that are already in results/<study>/runs/ are skipped: move them away to rerun them)
uv run python full_feedback_opc_full_window.py

# 4. R-scaling runs of Fig. 5: copy start.npz and start.json of the study folder into the new folder first
#    (results/full_feedback_study_..._R1.67e+06_..._thread/ and ..._R8.33e+06_..._thread/), so that all runs
#    share the start, then
uv run python full_feedback_opc_full_window.py --controllers DeepOPC-window --scenarios fault \
    --r-term F_EtOH=1666666.66 F_H2O=82304.526 T_in=0.00026666666 P_in=0.24          # 2 R
uv run python full_feedback_opc_full_window.py --controllers DeepOPC-window --scenarios fault \
    --r-term F_EtOH=8333333.3 F_H2O=411522.63 T_in=0.0013333333 P_in=1.2              # 10 R

# 5. figures and tables
uv run python plot_paper_results.py
uv run python plot_r_scaling.py
```

Measured on one workstation (NVIDIA RTX 4090, 32 logical cores), as a rough guide:

| Step | Time |
|---|---|
| Training of one network (300k steps) | 2.0 to 2.6 h |
| One closed-loop run of the masked DeepONet MPC (9 min, 90 steps) | 8 to 10 min |
| One closed-loop run of the unmasked DeepONet MPC, fault scenario | 50 min |
| One closed-loop run of the NARX MPC, fine / coarse grid | 4 to 6 h / 2.3 to 2.6 h |

Training holds one training set at a time in host memory: 20,000 runs in float16 are about 58 GB.

## Software

The networks are built and trained with PyTorch, the plant model, the integrators and the optimization problems
are formulated with CasADi (solved with IPOPT), and the NARX MPC uses do-mpc. Arrays are handled with NumPy, and the
figures are made with Matplotlib in the SciencePlots style:

```bibtex
@misc{paszke2019pytorchimperativestylehighperformance,
      title={PyTorch: An Imperative Style, High-Performance Deep Learning Library},
      author={Adam Paszke and Sam Gross and Francisco Massa and Adam Lerer and James Bradbury and Gregory Chanan and Trevor Killeen and Zeming Lin and Natalia Gimelshein and Luca Antiga and Alban Desmaison and Andreas Köpf and Edward Yang and Zach DeVito and Martin Raison and Alykhan Tejani and Sasank Chilamkurthy and Benoit Steiner and Lu Fang and Junjie Bai and Soumith Chintala},
      year={2019},
      eprint={1912.01703},
      archivePrefix={arXiv},
}

@article{andersson_casadi_2019,
  author = {Andersson, J. A. E. and Gillis, J. and Horn, G. and Rawlings, J. B. and Diehl, M.},
  title = {{CasADi} -- {A} software framework for nonlinear optimization and optimal control},
  journal = {Mathematical Programming Computation},
  year = {2019},
  volume = {11},
  number = {1},
  pages = {1--36},
  doi = {10.1007/s12532-018-0139-4}
}

@article{fiedler_do-mpc_2023,
  author = {Fiedler, F. and Karg, B. and Lüken, L. and Brandner, D. and Heinlein, M. and Brabender, F. and Lucia, S.},
  title = {do-mpc: Towards {FAIR} nonlinear and robust model predictive control},
  journal = {Control Engineering Practice},
  year = {2023},
  volume = {140},
  pages = {105676},
  doi = {10.1016/j.conengprac.2023.105676}
}

@article{harris2020array,
  title     = {Array programming with {NumPy}},
  author    = {Charles R. Harris and K. Jarrod Millman and St{\'{e}}fan J. van der Walt and Ralf Gommers and
               Pauli Virtanen and David Cournapeau and Eric Wieser and Julian Taylor and Sebastian Berg and
               Nathaniel J. Smith and Robert Kern and Matti Picus and Stephan Hoyer and Marten H. van Kerkwijk and
               Matthew Brett and Allan Haldane and Jaime Fern{\'{a}}ndez del R{\'{i}}o and Mark Wiebe and
               Pearu Peterson and Pierre G{\'{e}}rard-Marchant and Kevin Sheppard and Tyler Reddy and
               Warren Weckesser and Hameer Abbasi and Christoph Gohlke and Travis E. Oliphant},
  year      = {2020},
  journal   = {Nature},
  volume    = {585},
  number    = {7825},
  pages     = {357--362},
  doi       = {10.1038/s41586-020-2649-2}
}

@article{Hunter:2007,
  author    = {Hunter, J. D.},
  title     = {Matplotlib: A 2D graphics environment},
  journal   = {Computing in Science \& Engineering},
  volume    = {9},
  number    = {3},
  pages     = {90--95},
  publisher = {IEEE COMPUTER SOC},
  doi       = {10.1109/MCSE.2007.55},
  year      = {2007}
}

@article{SciencePlots,
  author    = {John D. Garrett},
  title     = {{garrettj403/SciencePlots}},
  month     = sep,
  year      = 2021,
  publisher = {Zenodo},
  version   = {1.0.9},
  doi       = {10.5281/zenodo.4106649},
  url       = {http://doi.org/10.5281/zenodo.4106649}
}
```

## License

The code is released under the MIT License, see `LICENSE`.

The physical model follows the SSMR benchmark (MIT License, see `LICENSE_SSMR_Benchmark`).
