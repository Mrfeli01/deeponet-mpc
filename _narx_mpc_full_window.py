"""NARX MPC with do-mpc for the full-window study: the benchmark of FullWindowExactPathConOPC.

Model. The one-second NARX (_narx_window_lib.NarxStep) as a discrete do-mpc model
(_torch2do_mpc.narx_window_do_mpc_model): the state is the stored profile (100 nodes per stage
plus the stage inlets, 1,616 values), the inputs are F_EtOH, F_H2O, T_in, P_in, the fouling
factor Pe_scale is a parameter. One model step is one input move of 6 s:
the NARX chained 6 times with the input held. Horizon N = 5 moves = 30 s, the
window of the DeepONet MPC.

The NARX has no continuous axial coordinate, so the cold spot cannot be located exactly. The
temperature limit is imposed on the grid instead (all stage-1 nodes of the NARX grid), as
do-mpc state bounds at the move instants t_1 .. t_N (6, 12, ..., 30 s; the states of the seconds
in between are inside the model step and not bounded).

Optimal control problem (do-mpc, discrete model, multiple shooting)

    min  (1/N) sum_{k=0}^{N-1} l(x_k, p_tv,k) + (1/N) m(x_N, p_tv,N) + sum_k (u_k - u_{k-1})^T R (u_k - u_{k-1})
    l = m = sum of the economic terms  weight * e(x_plant, Pe [, p_tv])

With x_0 fixed, l(x_0) is a constant, so the cost is the mean of the economic terms over the N
move instants plus the input-change penalty: the objective of FullWindowExactPathConOPC with
its evaluation instants at the moves (the stage terms summed and divided by their number).

The class has the interface of FullWindowExactPathConOPC (set_lb, set_input_bounds,
set_economic_objective, set_tvp, set_tvp_fun, add_scaling, setup, set_initial_state, make_step, data;
the input-change penalty in the settings, R_term), so that one closed-loop script runs both controllers.
"""

import time
from dataclasses import dataclass, field

import casadi as ca
import do_mpc
import numpy as np

from _deepOPC_full_window import INPUT_NAMES, _default_ipopt_options
from _physical_model import FIELD_NAMES
from _torch2do_mpc import narx_window_do_mpc_model

__all__ = ["NarxWindowMPCSettings", "NarxWindowMPC", "stored_index"]


@dataclass
class NarxWindowMPCSettings:
    """Tuning parameters of NarxWindowMPC.

    n_horizon           prediction (= control) horizon in moves (5 x 6 s = 30 s, the DeepONet's window)
    seconds_per_move    seconds per model step (the NARX chained this often, the input held)
    R_term              input-change penalty {input: R_i}: sum_k sum_i R_i (u_i,k - u_i,k-1)^2, physical units,
                        the weight taken as it is; inputs not listed: 0 (as FullWindowOPCSettings)
    symbol_type         CasADi symbols of the do-mpc model
    store_predictions   store the predicted plant profiles of every step in `data`
    nlpsol_opts         options of casadi.nlpsol("ipopt") (as the other MPCs)
    """

    n_horizon: int = 5
    seconds_per_move: int = 6
    R_term: dict = field(default_factory=dict)
    symbol_type: str = "MX"
    store_predictions: bool = True
    nlpsol_opts: dict = field(default_factory=_default_ipopt_options)


def stored_index(field_name, nodes, nodes_per_stage):
    """Positions of a field at plant nodes (0 .. 2 n - 1, no inlets) inside a stored profile (16 (n + 1))."""
    f, n = FIELD_NAMES.index(field_name), nodes_per_stage
    nodes = np.asarray(nodes, int)
    stage, node_in_stage = nodes // n, nodes % n
    return stage * 8 * (n + 1) + f * (n + 1) + 1 + node_in_stage


class NarxWindowMPC:
    """do-mpc MPC with the one-second NARX and grid temperature bounds (see the module docstring).

    network   trained _narx_window_lib.NarxStep
    settings  NarxWindowMPCSettings
    """

    def __init__(self, network, settings=None):
        self.network = network
        self.settings = settings or NarxWindowMPCSettings()
        self.n = network.nodes_per_stage
        self.model = None
        self.flags = {"setup": False, "initial_state": False}
        self._n_tvp, self._tvp_fun = 0, None
        n_stored = 16 * (self.n + 1)
        self._lower, self._upper = np.full(n_stored, -np.inf), np.full(n_stored, np.inf)
        self._input_bounds, self._economic_terms, self._scaling = {}, [], {}
        self._Pe = 1.0
        # the plant nodes inside the stored profile (the stage inlets left out), [stage][field][node]
        self._plant_index = np.concatenate([stored_index(f, np.arange(2 * self.n), self.n)
                                            for f in FIELD_NAMES]).reshape(8, 2, self.n).transpose(1, 0, 2).ravel()
        self.data = {key: [] for key in ("time_min", "x0", "Pe", "u", "cost", "solve_time_s", "iterations",
                                         "status", "success", "predicted_grid_min_T", "predicted_grid_min_z_node",
                                         "predicted_profiles", "tvp")}

    @property
    def t_step_min(self):
        return self.settings.seconds_per_move / 60

    # ------------------------------------------------------------------ configuration

    def _check_not_set_up(self):
        if self.flags["setup"]:
            raise RuntimeError("the MPC is already set up; configure it before setup()")

    def _check_nodes(self, nodes):
        nodes = np.atleast_1d(np.asarray(nodes, int))
        if nodes.size == 0 or nodes.min() < 0 or nodes.max() >= 2 * self.n:
            raise ValueError(f"nodes must be plant node indices 0 .. {2 * self.n - 1}")
        return nodes

    def set_lb(self, name, value, nodes):
        """Lower bound of a state field at plant nodes, at the move instants t_1 .. t_N (do-mpc state bounds)."""
        self._check_not_set_up()
        if name not in FIELD_NAMES:
            raise ValueError(f"unknown state field {name!r}; fields: {FIELD_NAMES}")
        index = stored_index(name, self._check_nodes(nodes), self.n)
        self._lower[index] = np.maximum(self._lower[index], value)

    def set_ub(self, name, value, nodes):
        """Upper bound of a state field at plant nodes, at t_1 .. t_N."""
        self._check_not_set_up()
        if name not in FIELD_NAMES:
            raise ValueError(f"unknown state field {name!r}; fields: {FIELD_NAMES}")
        index = stored_index(name, self._check_nodes(nodes), self.n)
        self._upper[index] = np.minimum(self._upper[index], value)

    def set_input_bounds(self, name, lower=None, upper=None):
        self._check_not_set_up()
        if name not in INPUT_NAMES:
            raise ValueError(f"{name!r} is not an input {INPUT_NAMES}")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"lower bound {lower} > upper bound {upper} for {name}")
        self._input_bounds[name] = (lower, upper)

    def set_economic_objective(self, function, weight):
        """Add weight * function(x_plant, Pe [, p_tv]) (mean over the move instants); x_plant: 16 n values."""
        self._check_not_set_up()
        if function.size_in(0) != (16 * self.n, 1):
            raise ValueError(f"function must take a plant profile ({16 * self.n}, 1)")
        self._economic_terms.append((function, float(weight)))

    def set_tvp(self, n_tvp):
        self._check_not_set_up()
        if n_tvp < 1:
            raise ValueError("n_tvp must be at least 1")
        self._n_tvp = int(n_tvp)

    def set_tvp_fun(self, function):
        """function(t_min) -> p_tv at the absolute time t_min (preview over the horizon)."""
        self._check_not_set_up()
        self._tvp_fun = function

    def add_scaling(self, name, value):
        """Scale a field (all its state entries) or an input in the solver (do-mpc scaling)."""
        self._check_not_set_up()
        if name not in FIELD_NAMES and name not in INPUT_NAMES:
            raise ValueError(f"{name!r} is neither a state field nor an input")
        if value <= 0:
            raise ValueError("the scaling must be positive")
        self._scaling[name] = float(value)

    # ------------------------------------------------------------------ setup

    def setup(self):
        """Check the configuration and build the do-mpc MPC."""
        for name, weight in self.settings.R_term.items():
            if name not in INPUT_NAMES:
                raise ValueError(f"R_term: {name!r} is not an input {INPUT_NAMES}")
            if weight < 0:
                raise ValueError(f"R_term: the weight of {name!r} must be non-negative")
        if not self._economic_terms and not any(self.settings.R_term.values()):
            raise RuntimeError("no objective: call set_economic_objective, or set settings.R_term")
        if np.any(self._lower > self._upper):
            raise ValueError("a lower state bound is above the upper bound")
        if (self._n_tvp > 0) != (self._tvp_fun is not None):
            raise RuntimeError("time-varying parameters need both set_tvp(n) and set_tvp_fun(function)")
        s = self.settings
        self.model = narx_window_do_mpc_model(self.network, s.seconds_per_move, s.symbol_type, self._n_tvp)
        mpc = do_mpc.controller.MPC(self.model)
        mpc.set_param(n_horizon=s.n_horizon, t_step=self.t_step_min, n_robust=0, store_full_solution=False,
                      use_terminal_bounds=True, nlpsol_opts=s.nlpsol_opts)

        # objective: the economic terms of the plant nodes, divided by N (mean over the move instants)
        profile, Pe = self.model._x["profile"], self.model._p["Pe_scale"]
        plant = profile[self._plant_index.tolist()]
        p_tv = self.model._tvp["p_tv"] if self._n_tvp else None
        economic = sum(weight * (function(plant, Pe) if function.n_in() == 2 else function(plant, Pe, p_tv))
                       for function, weight in self._economic_terms) / s.n_horizon
        mpc.set_objective(lterm=economic, mterm=economic)
        # do-mpc's rterm acts on the SCALED inputs: the factor R * scale^2 gives R (u_k - u_{k-1})^2 physically
        mpc.set_rterm(**{name: s.R_term.get(name, 0.0) * self._scaling.get(name, 1.0) ** 2 for name in INPUT_NAMES})

        mpc.bounds["lower", "_x", "profile"] = self._lower
        mpc.bounds["upper", "_x", "profile"] = self._upper
        for name, (lower, upper) in self._input_bounds.items():
            if lower is not None:
                mpc.bounds["lower", "_u", name] = lower
            if upper is not None:
                mpc.bounds["upper", "_u", name] = upper
        field_scale = np.array([self._scaling.get(name, 1.0) for name in FIELD_NAMES])
        mpc.scaling["_x", "profile"] = np.tile(np.repeat(field_scale, self.n + 1), 2)
        for name in INPUT_NAMES:
            mpc.scaling["_u", name] = self._scaling.get(name, 1.0)

        p_template = mpc.get_p_template(1)

        def p_fun(t_now):
            p_template["_p", 0] = self._Pe
            return p_template

        mpc.set_p_fun(p_fun)
        if self._n_tvp:
            tvp_template = mpc.get_tvp_template()

            def tvp_fun(t_now):
                t_now = float(np.asarray(t_now).ravel()[0])
                for k in range(s.n_horizon + 1):
                    tvp_template["_tvp", k, "p_tv"] = np.asarray(self._tvp_fun(t_now + k * self.t_step_min), float)
                return tvp_template

            mpc.set_tvp_fun(tvp_fun)
        mpc.setup()
        self.mpc = mpc
        self._cost = ca.Function("cost", [mpc.nlp["x"], mpc.nlp["p"]], [mpc.nlp["f"]])
        is_temperature = (np.arange(len(self._lower)) // (self.n + 1)) % 8 == 7
        self._grid_index = np.flatnonzero(np.isfinite(self._lower) & is_temperature)
        self.flags["setup"] = True

    # ------------------------------------------------------------------ initial state and step

    def set_initial_state(self, x0, u_prev, Pe):
        """The first stored profile (16 (n + 1)), the inputs applied so far (4), Pe; initial guess = x0, u_prev."""
        if not self.flags["setup"]:
            raise RuntimeError("call setup() first")
        self._Pe = float(Pe)
        self.mpc.x0 = np.asarray(x0, float).ravel()
        self.mpc.u0 = np.asarray(u_prev, float).ravel()
        self.mpc.set_initial_guess()
        self._step = 0
        self.flags["initial_state"] = True

    def make_step(self, x0, Pe):
        """Solve the OCP for the stored profile x0 and Pe; return the 4 inputs to apply.

        Appends to `data`: time, x0, Pe, the applied input, cost, solve time, iterations, IPOPT
        status, the predicted coldest temperature on the constrained grid at t_1 and its node,
        p_tv, and, with store_predictions, the predicted plant profiles at t_1 .. t_N (N, 16 n)."""
        if not (self.flags["setup"] and self.flags["initial_state"]):
            raise RuntimeError("call setup() and set_initial_state() first")
        self._Pe = float(Pe)
        x0 = np.asarray(x0, float).ravel()
        start = time.perf_counter()
        u = np.array(self.mpc.make_step(x0.reshape(-1, 1))).ravel()
        solve_time = time.perf_counter() - start
        stats = self.mpc.solver_stats
        stored = np.array([np.array(self.mpc.opt_x_num_unscaled["_x", k, 0, -1]).ravel()
                           for k in range(1, self.settings.n_horizon + 1)])            # (N, 16 (n + 1))

        d = self.data
        d["time_min"].append(self._step * self.t_step_min)
        d["x0"].append(x0)
        d["Pe"].append(self._Pe)
        d["u"].append(u)
        d["cost"].append(float(self._cost(self.mpc.opt_x_num, self.mpc.opt_p_num)))
        d["solve_time_s"].append(solve_time)
        d["iterations"].append(int(stats.get("iter_count", -1)))
        d["status"].append(stats.get("return_status", ""))
        d["success"].append(bool(stats.get("success", False)))
        if len(self._grid_index):
            coldest = int(np.argmin(stored[0, self._grid_index]))
            d["predicted_grid_min_T"].append(float(stored[0, self._grid_index[coldest]]))
            d["predicted_grid_min_z_node"].append(int(self._grid_index[coldest] % (self.n + 1)))   # 1 .. n
        else:
            d["predicted_grid_min_T"].append(np.nan)
            d["predicted_grid_min_z_node"].append(-1)
        if self._n_tvp:
            d["tvp"].append(np.array([np.asarray(self._tvp_fun(d["time_min"][-1] + k * self.t_step_min), float)
                                      for k in range(1, self.settings.n_horizon + 1)]))
        if self.settings.store_predictions:
            d["predicted_profiles"].append(stored[:, self._plant_index])               # (N, 16 n)
        self._step += 1
        return u
